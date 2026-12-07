import {createTrajectoryMap} from './lab/trajectory-map.js';
import {loadEmbeddingSpace, compareAlignedTokens} from './lab/embedding-space.js';
import {createTokenLookup} from './lab/token-lookup.js';
import {mountDictionary} from './lab/dictionary-view.js';
import * as decoder from './lab/decode.js';

const byId = id => document.getElementById(id);
const textNode = (tag, text, className) => {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  return element;
};

let release;
let decodeEvents;
let describeToken;
let patient;
let selectedRun;
let trajectoryMap;
let geometry;
let revealed = 0;
let playbackTimer;
let worker;
let activeRun;
let weightsReady = false;
let runNumber = 0;
const browserRuns = new Map();
const hiddenPaths = new Map();

// Only synthetic token IDs and local display choices are retained in this tab.
// Checkpoint identity scopes each case, so a new release starts a fresh session.
function caseStorageKey(id) { return `seek.lab.paths.v1.${release.model.sha256}.${release.sample.revision}.${id}`; }

function saveCase(id) {
  const records = (browserRuns.get(id) || []).filter(run => run.ids.length).map(run => ({
    number: run.number, seed: run.seed, ids: run.ids, complete: Boolean(run.complete),
  }));
  try {
    window.sessionStorage.setItem(caseStorageKey(id), JSON.stringify({records, hidden: [...hiddenPaths.get(id)]}));
  } catch { /* The in-memory runs remain available if storage is full or unavailable. */ }
}

function browserPath(caseId, number, seed, ids = [], complete = false) {
  return {caseId, number, seed, ids, complete, temperature: 0.8, source: 'browser', key: `live-${number}`,
    name: `Browser run ${number}`, short: `L${number}`, color: `hsl(${(277 + (number - 1) * 137.508) % 360} 72% 78%)`};
}

function restoreCases() {
  const numbers = new Set();
  for (const item of release.cases) {
    const runs = [];
    let hidden = ['observed'];
    try {
      const saved = JSON.parse(window.sessionStorage.getItem(caseStorageKey(item.id)) || 'null');
      if (Array.isArray(saved?.records)) {
        for (const record of saved.records) {
          if (!record || !Number.isSafeInteger(record.number) || record.number < 1 || numbers.has(record.number) ||
            !Number.isInteger(record.seed) || record.seed < 0 || record.seed > 4294967295 ||
            !Array.isArray(record.ids) || !record.ids.length || record.ids.length > 32 ||
            !record.ids.every(id => Number.isInteger(id) && id >= 0 && id < release.vocabulary.length)) continue;
          const run = browserPath(item.id, record.number, record.seed, record.ids, record.complete === true);
          if (!run.complete) run.name += ' (partial)';
          runs.push(run); numbers.add(run.number); runNumber = Math.max(runNumber, run.number);
        }
      }
      const keys = new Set(['observed', ...item.replays.map((_, i) => `recorded-${i}`), ...runs.map(run => run.key)]);
      if (Array.isArray(saved?.hidden)) hidden = saved.hidden.filter(key => keys.has(key));
    } catch { /* A tab without a previous usable session starts with the released paths. */ }
    browserRuns.set(item.id, runs);
    hiddenPaths.set(item.id, new Set(hidden));
  }
}

function setVisibility(key, show) {
  const hidden = hiddenPaths.get(patient.id);
  if (show) hidden.delete(key); else hidden.add(key);
  saveCase(patient.id);
  updateMap();
}

const categoryColors = {
  encounter_start: '#00776b', encounter_end: '#00776b', diagnosis: '#9b563e',
  procedure: '#435d8b', medication: '#8b5982', numeric_lab: '#50748f', time: '#768079',
};

function fillSelect(select, choices, selected) {
  select.replaceChildren(...choices.map(({ value, label }) => new Option(label, value)));
  if (choices.some(choice => choice.value === selected)) select.value = selected;
}

function runs() {
  return patient.replays.map((replay, index) => ({
    ...replay,
    key: `recorded-${index}`,
    name: `Recorded run ${String.fromCharCode(65 + index)}`,
    source: 'recorded',
  })).concat(browserRuns.get(patient.id) || []);
}

function paths() {
  return [...runs(), { key: 'observed', name: 'Observed continuation', ids: patient.observed, source: 'observed' }];
}

// Context gives later code pieces and measurement values their names. A
// partial event can only use the tokens currently visible in this view.
function tokenDescriptions(ids, prefix = []) {
  const sequence = [...prefix, ...ids];
  const descriptions = [];
  for (const event of decodeEvents(sequence, release.vocabulary)) {
    for (let index = Math.max(prefix.length, event.start); index < event.end; index++) {
      const token = describeToken(sequence[index], release.vocabulary);
      const label = event.category === 'time' ? token.label : event.label;
      descriptions.push({ ...token, label, id: sequence[index] });
    }
  }
  return descriptions;
}

function renderTokens(element, ids, prefix = []) {
  if (!ids.length) {
    element.replaceChildren(textNode('p', 'No tokens revealed yet.', 'lab-note'));
    return;
  }
  const stream = document.createElement('ol');
  stream.className = 'lab-token-list';
  for (const token of tokenDescriptions(ids, prefix)) {
    const row = document.createElement('li');
    row.className = 'lab-token';
    const link = textNode('a', `ID ${token.id} · ${token.token}`);
    link.href = '#token-' + token.id;
    const code = textNode('code');
    code.replaceChildren(link);
    row.append(textNode('span', token.label), code);
    stream.append(row);
  }
  element.replaceChildren(stream);
}

function renderEvents(element, events, emptyMessage) {
  if (!events.length) {
    element.replaceChildren(textNode('li', emptyMessage, 'lab-empty'));
    return;
  }
  element.replaceChildren(...events.map(event => {
    const row = document.createElement('li');
    row.dataset.kind = event.category;
    if (categoryColors[event.category]) row.style.setProperty('--event-color', categoryColors[event.category]);
    const body = textNode('span', event.label);
    if (event.detail) body.append(textNode('small', event.detail, 'event-code'));
    if (event.measurementRanges?.length) {
      const ranges = event.measurementRanges.map(range => range.label).join(' or ');
      body.append(textNode('small', 'Fitted range · ' + ranges, 'event-code'));
    }
    if (event.measurementNote && (!event.measurementRanges?.length || event.measurementNote.includes('omits the unit')))
      body.append(textNode('small', event.measurementNote, 'event-code'));
    row.append(body);
    return row;
  }));
}

// Decode against the prefix so a generated code component or lab value can
// finish an event that began in the supplied patient history.
function continuationEvents(ids) {
  if (!ids.length) return [];
  const boundary = patient.prompt.length;
  return decodeEvents([...patient.prompt, ...ids], release.vocabulary).filter(event => event.end > boundary);
}

function stopPlayback() {
  clearInterval(playbackTimer);
  playbackTimer = undefined;
  const play = byId('playback');
  const label = revealed >= (selectedRun?.ids.length || 0) ? 'Replay trajectory' : 'Play trajectory';
  play.firstElementChild.classList.remove('is-paused-icon');
  play.title = label;
  play.setAttribute('aria-label', label);
}

function updateMap() {
  const comparing = !byId('compare-view').hidden;
  trajectoryMap.update({
    caseId: patient.id,
    prompt: patient.prompt,
    vocabulary: release.vocabulary,
    paths: paths(),
    hiddenKeys: hiddenPaths.get(patient.id),
    activeKey: selectedRun.key,
    followTail: Boolean(playbackTimer) || selectedRun.key === activeRun?.key,
    revealed,
    compareKeys: comparing ? [byId('compare-a').value, byId('compare-b').value] : [],
  });
}

function chooseMapPath(key) {
  if (key === 'observed') {
    byId('compare-a').value = selectedRun.key;
    refreshChoices();
    byId('compare-b').value = key;
    showView(true);
  } else if (key !== 'history') {
    if (selectedRun.key !== key) selectRun(key);
    showView(false);
  }
}

function drawPlayer() {
  updateMap();
  const ids = selectedRun.ids.slice(0, revealed);
  const total = selectedRun.ids.length;
  const playingLive = activeRun?.key === selectedRun.key;
  const events = continuationEvents(ids);
  byId('path-note').textContent = selectedRun.source === 'recorded'
    ? 'This continuation was sampled ahead of time from the released SEEK-T checkpoint.'
    : 'This continuation was sampled in your browser from the released SEEK-T checkpoint.';
  byId('trajectory-meta').textContent = `Seed ${selectedRun.seed} · Temp. ${selectedRun.temperature}`;
  byId('counter').textContent = `${revealed} / ${total}`;
  const slider = byId('playhead');
  slider.max = total || 1;
  slider.value = revealed;
  slider.setAttribute('aria-valuetext', `${revealed} of ${total} tokens`);
  slider.disabled = !total || playingLive;
  byId('playback').disabled = slider.disabled;
  byId('event-count').textContent = `${events.length} ${events.length === 1 ? 'item' : 'items'}`;
  renderEvents(byId('output-events'), events, playingLive ? 'Waiting for the first sampled token…' : 'The model starts from the end of the input. Press play or move the slider to reveal tokens.');
  renderTokens(byId('output-tokens'), ids, patient.prompt);
  if (playbackTimer || playingLive) {
    const list = byId('output-events');
    list.scrollTop = list.scrollHeight;
  }
}

function selectRun(key) {
  selectedRun = runs().find(run => run.key === key) || runs()[0];
  revealed = selectedRun.ids.length;
  refreshChoices();
  stopPlayback();
  drawPlayer();
  byId('output-events').scrollTop = 0;
}

function refreshChoices() {
  const all = paths();
  const choices = all.map(path => ({ value: path.key, label: path.source === 'browser' ? `${path.short} · ${path.name} · seed ${path.seed}` : path.name }));
  fillSelect(byId('trajectory'), choices.filter(choice => choice.value !== 'observed'), selectedRun?.key);
  const first = byId('compare-a');
  const second = byId('compare-b');
  fillSelect(first, choices, first.value);
  const otherChoices = choices.filter(choice => choice.value !== first.value);
  fillSelect(second, otherChoices, second.value);
}

function tokenGroup(category) {
  if (category === 'time') return 'time';
  if (category.startsWith('encounter_') || category === 'department_specialty') return 'visit';
  if (['medication', 'diagnosis', 'numeric_lab', 'procedure', 'quantile', 'chief_complaint', 'chief_complaint_body_location'].includes(category)) return 'clinical';
  return 'context';
}

function drawTokenStrip(element, tokens, columns) {
  element.style.gridTemplateColumns = `repeat(${Math.max(1, columns)}, minmax(0,1fr))`;
  element.replaceChildren(...tokens.map(({ label, token, category }, index) => {
    const mark = document.createElement('span');
    mark.dataset.group = tokenGroup(category);
    mark.title = `Token ${index + 1} · ${label} (${token})`;
    return mark;
  }));
}

function compare() {
  updateMap();
  const all = paths();
  const first = all.find(path => path.key === byId('compare-a').value);
  const second = all.find(path => path.key === byId('compare-b').value);
  const columns = Math.max(first.ids.length, second.ids.length);
  const firstTokens = tokenDescriptions(first.ids, patient.prompt);
  const secondTokens = tokenDescriptions(second.ids, patient.prompt);
  drawTokenStrip(byId('strip-a'), firstTokens, columns);
  drawTokenStrip(byId('strip-b'), secondTokens, columns);
  let common = 0;
  const limit = Math.min(first.ids.length, second.ids.length);
  while (common < limit && first.ids[common] === second.ids[common]) common += 1;
  let difference;
  if (!limit) difference = 'A continuation has no tokens yet.';
  else if (common < limit) {
    const left = firstTokens[common];
    const right = secondTokens[common];
    difference = `The paths first differ at token ${common + 1}. ${first.name} encodes “${left.label}” and ${second.name} encodes “${right.label}”.`;
    if (left.label === right.label) difference += ` The underlying tokens are ${left.token} and ${right.token}.`;
  }
  else if (first.ids.length === second.ids.length) difference = `Both paths contain the same ${common} tokens.`;
  else difference = `The first ${common} tokens match. One path continues beyond this point.`;
  byId('divergence').textContent = difference;
  const landmarks = byId('aligned-matches');
  landmarks.replaceChildren();
  const {firstMatch, nearest} = compareAlignedTokens(first.ids, second.ids, geometry);
  function mapLink(index, label) {
    const button = textNode('button', label);
    button.type = 'button';
    button.addEventListener('click', () => {
      const hidden = hiddenPaths.get(patient.id);
      if (hidden.has(first.key) || hidden.has(second.key)) {
        hidden.delete(first.key);
        hidden.delete(second.key);
        saveCase(patient.id);
        updateMap();
      }
      if (trajectoryMap.inspectToken(first.key, patient.prompt.length + index + 1)) {
        const host = byId('trajectory-map');
        host.focus({preventScroll: true});
        host.scrollIntoView({block: 'start'});
      }
    });
    landmarks.append(button);
  }
  if (firstMatch !== null) mapLink(firstMatch, `First shared token after the split · ${firstMatch + 1}`);
  if (nearest) mapLink(nearest.index, `Closest different tokens · ${nearest.index + 1} (cosine ${nearest.score.toFixed(3)})`);
  for (const [side, path] of [['a', first], ['b', second]]) {
    byId(`lane-label-${side}`).textContent = path.source === 'observed' ? 'Simulated record' : `Model · seed ${path.seed}`;
    renderEvents(byId(`lane-${side}`), continuationEvents(path.ids), 'No continuation yet.');
    byId(`lane-${side}`).scrollTop = 0;
  }
}

function showView(comparison) {
  stopPlayback();
  byId('view-one').setAttribute('aria-pressed', String(!comparison));
  byId('view-compare').setAttribute('aria-pressed', String(comparison));
  byId('single-view').hidden = comparison;
  byId('compare-view').hidden = !comparison;
  if (comparison) compare();
  else updateMap();
}

function showNextTokenProbabilities() {
  const next = patient.nextToken;
  const section = byId('next-draw');
  section.hidden = !next;
  if (!next) return;
  byId('draw-note').textContent = `Chance of each next token when the model samples from this history at temperature ${next.temperature}.`;
  const rows = next.top.map(({id, probability}) => ({
    ...describeToken(id, release.vocabulary),
    probability,
  }));
  rows.push({label: 'All other tokens', probability: next.remainingProbability});
  byId('probabilities').replaceChildren(...rows.map(({label, token, detail, probability}) => {
    const row = document.createElement('li');
    const caption = textNode('span', label, 'prob-label');
    if (token) {
      caption.title = `${label} (${token})`;
      if (detail) caption.append(textNode('small', detail, 'event-code'));
      else caption.append(textNode('span', ` (${token})`, 'sr-only'));
    } else {
      row.className = 'prob-other';
    }
    const percent = probability * 100;
    const display = percent > 0 && percent < 1 ? Number(percent.toPrecision(2)) : percent.toFixed(1);
    const value = textNode('span', `${display}%`, 'prob-value');
    const track = textNode('span', '', 'prob-track');
    track.setAttribute('aria-hidden', 'true');
    const bar = document.createElement('span');
    bar.style.width = `${percent}%`;
    track.append(bar);
    row.append(caption, value, track);
    return row;
  }));
}

function showPatient(id) {
  patient = release.cases.find(item => item.id === id);
  byId('case-description').textContent = patient.description;
  showNextTokenProbabilities();
  byId('prompt-length').textContent = `${patient.prompt.length} tokens`;
  const history = decodeEvents(patient.prompt, release.vocabulary);
  const visits = history.filter(event => event.category === 'encounter_start').length;
  byId('history-summary').textContent = `Read the shared history · ${visits} ${visits === 1 ? 'visit' : 'visits'}`;
  renderEvents(byId('shared-history'), history, 'No history events.');
  renderEvents(byId('history-events'), history.slice(-5), 'No history events.');
  renderTokens(byId('history-tokens'), patient.prompt);
  byId('history-tokens').closest('details').open = false;
  byId('output-inspector').open = false;
  if (!activeRun) byId('run-status').replaceChildren();
  selectRun('recorded-0');
  byId('compare-a').value = 'recorded-0';
  refreshChoices();
  byId('compare-b').value = 'recorded-1';
  showView(false);
}

function togglePlayback() {
  if (playbackTimer) { stopPlayback(); return; }
  if (revealed === selectedRun.ids.length) revealed = 0;
  const play = byId('playback');
  play.firstElementChild.classList.add('is-paused-icon');
  play.title = 'Pause trajectory';
  play.setAttribute('aria-label', 'Pause trajectory');
  drawPlayer();
  byId('output-events').scrollTop = 0;
  playbackTimer = setInterval(() => {
    revealed += 1;
    drawPlayer();
    if (revealed === selectedRun.ids.length) stopPlayback();
  }, 400);
}

function setBusy(busy) {
  for (const id of ['seed', 'length', 'generate']) byId(id).disabled = busy;
  byId('cancel').hidden = !busy;
  byId('generate').textContent = busy ? 'Running SEEK-T…' : weightsReady ? 'Generate trajectory' : 'Load SEEK-T and generate';
  byId('download-note').textContent = weightsReady ? 'Checkpoint loaded in this browser tab.' : 'First run downloads about 26.4 MB of model weights.';
  if (!busy) byId('load-progress').hidden = true;
}

function viewOutputLink(run) {
  const a = textNode('a', `Inspect ${run.short}`);
  a.href = '#output-heading';
  a.addEventListener('click', () => {
    if (patient.id !== run.caseId) { byId('patient').value = run.caseId; showPatient(run.caseId); }
    setVisibility(run.key, true);
    byId('model-io').open = true;
    selectRun(run.key);
    showView(false);
  });
  return a;
}

function finishRun(reason, message) {
  const run = activeRun;
  if (!run) return;
  activeRun = undefined;
  const records = browserRuns.get(run.caseId);
  run.complete = reason === 'done';
  if (!run.complete) {
    worker?.terminate();
    worker = undefined;
    weightsReady = false;
    if (run.ids.length) run.name += ' (partial)';
    else { records.splice(records.indexOf(run), 1); hiddenPaths.get(run.caseId).delete(run.key); }
  } else byId('seed').value = (run.seed + 1) >>> 0;
  saveCase(run.caseId);
  setBusy(false);
  if (patient.id === run.caseId) {
    if (selectedRun.key === run.key) selectRun(run.ids.length || run.complete ? run.key : 'recorded-0');
    else { refreshChoices(); updateMap(); }
    if (!byId('compare-view').hidden) compare();
  }
  const status = byId('run-status');
  status.textContent = message;
  if (run.ids.length) status.append(document.createTextNode(' '), viewOutputLink(run));
}

function receiveWorker({ data }) {
  if (!activeRun) return;
  const progress = byId('load-progress');
  const status = byId('run-status');
  switch (data.type) {
    case 'loading':
      progress.hidden = false;
      progress.max = data.total || release.model.bytes;
      progress.value = data.loaded || 0;
      status.textContent = `Downloading model weights (${Math.round(100 * progress.value / progress.max)}%).`;
      break;
    case 'prefill':
      progress.hidden = true;
      weightsReady = true;
      status.textContent = 'Reading the input tokens…';
      break;
    case 'token':
      activeRun.ids.push(data.id);
      saveCase(activeRun.caseId);
      status.textContent = `Sampling ${activeRun.short} for ${activeRun.caseId} · token ${activeRun.ids.length} of up to ${byId('length').value}…`;
      if (patient.id !== activeRun.caseId) break;
      if (selectedRun.key === activeRun.key) { revealed = activeRun.ids.length; drawPlayer(); }
      if (!byId('compare-view').hidden) compare();
      else if (selectedRun.key !== activeRun.key) updateMap();
      break;
    case 'done':
      weightsReady = true;
      finishRun('done', `Generated ${activeRun.short} for ${activeRun.caseId} · ${activeRun.ids.length} tokens, seed ${activeRun.seed}.`);
      break;
    case 'error':
      finishRun('error', `Couldn’t finish this run. ${data.message || 'Try again or explore a recorded run.'}`);
      break;
  }
}

function generate(event) {
  event.preventDefault();
  if (activeRun) return;
  const seed = Number(byId('seed').value);
  const temperature = 0.8;
  activeRun = browserPath(patient.id, ++runNumber, seed);
  browserRuns.get(patient.id).push(activeRun);
  selectRun(activeRun.key);
  showView(false);
  setBusy(true);
  byId('run-status').textContent = weightsReady ? 'Starting the next run…' : 'Opening the released checkpoint…';
  try {
    if (!worker) {
      worker = new Worker(new URL('./lab/worker.js', import.meta.url), { type: 'module' });
      const owner = worker;
      worker.onmessage = event => { if (worker === owner) receiveWorker(event); };
      worker.onerror = event => worker === owner && finishRun('error', `Couldn’t start model inference. ${event.message || 'The recorded runs remain available.'}`);
      worker.onmessageerror = () => worker === owner && finishRun('error', 'The inference worker stopped responding. Try generating again.');
    }
    worker.postMessage({ type: 'generate', prompt: patient.prompt, seed, temperature, maxTokens: Number(byId('length').value) });
  } catch (error) {
    finishRun('error', `Couldn’t start model inference. ${error.message}`);
  }
}

function attachControls() {
  byId('patient').addEventListener('change', event => showPatient(event.target.value));
  byId('trajectory').addEventListener('change', event => {
    const key = event.target.value;
    if (hiddenPaths.get(patient.id).has(key)) setVisibility(key, true);
    selectRun(key);
  });
  byId('view-one').addEventListener('click', () => showView(false));
  byId('view-compare').addEventListener('click', () => showView(true));
  byId('compare-a').addEventListener('change', () => { refreshChoices(); compare(); });
  byId('compare-b').addEventListener('change', compare);
  byId('playhead').addEventListener('input', event => { revealed = Number(event.target.value); stopPlayback(); drawPlayer(); });
  byId('playback').addEventListener('click', togglePlayback);
  byId('generate-form').addEventListener('submit', generate);
  byId('cancel').addEventListener('click', () => finishRun('stopped', 'Stopped the run.'));
  document.addEventListener('visibilitychange', () => { if (document.hidden) stopPlayback(); });
  window.addEventListener('pagehide', () => { stopPlayback(); if (activeRun) finishRun('stopped', 'Stopped when leaving the lab.'); });
}

async function boot() {
  const state = byId('boot-state');
  try {
    async function jsonAsset(file) {
      const response = await fetch(new URL('./lab/' + file, import.meta.url));
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    }
    const [cases, fitted] = await Promise.allSettled([jsonAsset('cases.json'), jsonAsset('tokenizer-lookup.json')]);
    if (cases.status === 'rejected') throw cases.reason;
    release = cases.value;
    let lookup;
    try {
      if (fitted.status === 'rejected') throw fitted.reason;
      lookup = createTokenLookup(release.vocabulary, fitted.value);
    } catch {
      byId('dict-status').textContent = 'The fitted token dictionary could not be loaded. Reload the page to try again.';
    }
    decodeEvents = lookup ? lookup.decode : decoder.decodeEvents;
    describeToken = lookup ? lookup.byId : decoder.describeToken;
    restoreCases();
    trajectoryMap = createTrajectoryMap(byId('trajectory-map'), {onSelectPath: chooseMapPath, onVisibilityChange: setVisibility, lookup});
    fillSelect(byId('patient'), release.cases.map(c => ({ value: c.id, label: c.title })));
    const params = new URLSearchParams(window.location.search);
    const startCase = release.cases.find(example => example.id === params.get('case')) || release.cases[0];
    byId('patient').value = startCase.id;
    showPatient(startCase.id);
    attachControls();
    state.hidden = true;
    byId('workspace').hidden = false;
    if (params.get('compare') === 'rejoin') {
      setVisibility('recorded-0', true);
      setVisibility('recorded-1', true);
      byId('model-io').open = true;
      showView(true);
      const {firstMatch} = compareAlignedTokens(startCase.replays[0].ids, startCase.replays[1].ids);
      if (firstMatch !== null) trajectoryMap.inspectToken('recorded-0', startCase.prompt.length + firstMatch + 1);
      if (window.location.hash === '#trajectory-map') byId('trajectory-map').scrollIntoView();
    }
    function revealDetailsLink() {
      const target = document.getElementById(window.location.hash.slice(1));
      if (!target?.closest('#model-io') || target.id === 'model-io') return;
      for (let node = target; node; node = node.parentElement) if (node.tagName === 'DETAILS') node.open = true;
      if (target.closest('#compare-view') || target.id === 'view-compare') showView(true);
      else if (target.closest('#single-view') || target.id === 'view-one') showView(false);
      target.scrollIntoView({block: 'start'});
    }
    window.addEventListener('hashchange', revealDetailsLink);
    revealDetailsLink();
    if (lookup) mountDictionary(lookup, lookup.byToken('LOINC//4544-3')?.id);
    loadEmbeddingSpace(release, space => {
      geometry = space;
      trajectoryMap.setGeometry(space);
      if (!byId('compare-view').hidden) compare();
    }).catch(() => trajectoryMap.setGeometry(null));
  } catch (error) {
    const retry = textNode('button', 'Retry');
    retry.type = 'button';
    retry.addEventListener('click', () => location.reload());
    state.replaceChildren(document.createTextNode('The tutorial data could not be loaded. '), retry);
    console.error('SEEK tutorial failed to load', error);
  }
}
boot();
