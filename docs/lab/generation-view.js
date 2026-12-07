import { decodeEvents } from './decode.js';
import { MODEL, MODEL_CONTEXT } from './inference.mjs';
import { drawDecisions, STEPS_PER_PAGE } from './generation-diagram.js';
import { createTokenLookup } from './token-lookup.js';

const get = id => document.getElementById(id);
const make = (tag, className, value) => {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (value !== undefined) el.textContent = value;
  return el;
};

function percent(value) {
  if (value > 0 && value < .0001) return '<0.01%';
  if (value < 1 && value > .999) return '>99.9%';
  const digits = value > 0 && value < .01 ? 2 : 1;
  return (value * 100).toLocaleString('en-US', { maximumFractionDigits:digits }) + '%';
}

async function asset(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw Error('Could not load ' + name);
  return response.json();
}

function start(tutorial, tree, dictionary) {
  if (tree.modelRevision !== tutorial.model.revision || tree.sampleRevision !== tutorial.sample.revision ||
      tree.weightSha256 !== tutorial.model.sha256) throw Error('Mismatched SEEK-T assets.');
  const lookup = createTokenLookup(tutorial.vocabulary, dictionary);
  const cases = new Map(tutorial.cases.map(c => [c.id, c]));
  const selector = get('generation-case');
  for (const c of cases.values()) {
    if (JSON.stringify(c.prompt) !== JSON.stringify(tree.cases[c.id]?.prompt)) throw Error('Mismatched prompt.');
    selector.add(new Option(c.title, c.id));
  }
  selector.value = 'ambulatory';
  // Each node keeps the original conditional distribution and any explored children.
  let history, steps, path, inspect, first, selected;
  let worker = null, pending = false, liveEnabled = false, liveError = '';
  let checkpointFile = null;
  const makeStep = () => ({choices:null, children:new Map()});

  function stopWork() {
    if (worker) worker.terminate();
    worker = null;
    pending = false;
    liveEnabled = false;
  }
  function selectCase() {
    if (pending) stopWork();
    history = cases.get(selector.value);
    path = [];
    steps = [makeStep()];
    inspect = first = 0;
    selected = null;
    liveError = '';
    get('history-summary').textContent = history.description;
    get('history-toggle').textContent = 'Inspect the ' + history.prompt.length + ' input tokens';
    get('history-tokens').replaceChildren(...history.prompt.map(id => {
      const row = lookup.byId(id);
      const item = make('li', '', row.label);
      item.append(make('code', '', row.token));
      return item;
    }));
    get('history-toggle').parentElement.open = false;
    refresh();
  }
  function closed() {
    return tree.terminal.includes(path.at(-1)) || history.prompt.length + path.length >= MODEL_CONTEXT;
  }
  function decisionCount() {
    return path.length + (closed() ? 0 : 1);
  }
  function pageNear(i) {
    first = Math.floor(i / STEPS_PER_PAGE) * STEPS_PER_PAGE;
  }
  function diagram() {
    const total = decisionCount();
    first = Math.min(first, Math.max(0, total - 1));
    const count = Math.min(STEPS_PER_PAGE, total - first);
    drawDecisions(get('generation-branches'), {first, count, steps, path, prompt:history.prompt, inspect, selected, lookup, percent,
      onPick:pickFromDiagram, onLabel:text => { get('trace-focus').textContent = text; }});
    get('trace-nav').hidden = total <= STEPS_PER_PAGE;
    get('trace-range').textContent = (first + 1) + '–' + (first + count) + ' of ' + total;
    get('trace-earlier').disabled = first <= 0;
    get('trace-later').disabled = first + count >= total;
    get('trace-jump').max = total;
    get('trace-jump').value = Math.min(inspect + 1, total);
    const visiblePath = path.slice(first, first + count);
    get('trace-sequence').hidden = !visiblePath.length;
    get('trace-labels').start = first + 1;
    get('trace-labels').replaceChildren(...visiblePath.map((id, index) => {
      const item = make('li', '', lookup.byId(id).label);
      const other = steps[first + index].choices.filter(([candidate]) => candidate !== id);
      const labels = other.map(([candidate, p]) => lookup.byId(candidate).label + ' (' + percent(p) + ')');
      item.append(make('span', 'gen-other-choices', 'Other choices · ' + labels.join(' · ')));
      return item;
    }));
    const picked = path[inspect];
    get('trace-focus').textContent = picked !== undefined
      ? 'Step ' + (inspect + 1) + ' appended ' + lookup.byId(picked).label + '.'
      : 'The numbers beside the nodes are tokenizer IDs.';
  }

  function refresh() {
    const latest = inspect === path.length;
    const finished = latest && closed();
    const node = steps[inspect];
    if (!finished && !node.choices && inspect < tree.depth) {
      node.choices = tree.cases[history.id].nodes[path.slice(0, inspect).join('.')];
      if (!node.choices) throw new Error('Missing recorded distribution for this decision.');
    }
    get('context-length').textContent = (history.prompt.length + path.length) + ' tokens';
    get('generation-reset').disabled = !path.length;
    get('generation-undo').disabled = !path.length;
    get('return-latest').hidden = latest;
    get('step-position').textContent = finished ? path.length + ' tokens appended' :
      'Step ' + (inspect + 1) + ' · Predict token ' + (history.prompt.length + inspect + 1);
    get('step-source').textContent = finished ? '' : inspect < tree.depth ? 'Recorded scores' : 'Live SEEK-T';
    get('generation-step').textContent = finished ? 'Your generated trajectory' : latest ? 'Choose the next token' : 'Revisit this decision';
    get('generation-choices').hidden = !node.choices || finished;
    get('generation-finished').hidden = !finished;
    get('generation-live').hidden = Boolean(node.choices) || finished;
    get('generation-append').disabled = selected === null || (!latest && selected === path[inspect]);
    get('generation-append').textContent = latest ? 'Append token' : 'Branch from this step';
    get('draw-description').textContent = latest
      ? 'A draw weights these three choices in proportion to their displayed probabilities.'
      : 'Starting a branch keeps the history through the previous step and replaces the following continuation.';
    if (finished) {
      get('generation-conclusion').textContent = tree.terminal.includes(path.at(-1))
        ? 'The selected token closes this patient’s timeline. Undo it to explore another outcome.'
        : 'The full sequence has reached SEEK-T’s 8,192-token context limit.';
      get('decoded-result').replaceChildren(...decodeEvents(path, tutorial.vocabulary).map(e => make('li', '', e.label)));
    } else if (node.choices) {
      showChoices(node.choices);
    } else {
      showLive();
      if (liveEnabled && !pending && !liveError) score();
    }
    diagram();
  }

  function showChoices(choices) {
    const legend = make('legend', 'sr-only', 'Next-token choices ranked by probability');
    get('candidate-list').replaceChildren(legend, ...choices.map(([id, p]) => {
      const row = lookup.byId(id);
      const label = make('label', 'gen-choice');
      const input = make('input');
      input.type = 'radio';
      input.name = 'candidate';
      input.value = id;
      input.checked = selected === id;
      const track = make('span', 'gen-prob-track');
      track.setAttribute('aria-hidden', 'true');
      const bar = make('span');
      bar.style.width = (100 * p) + '%';
      track.append(bar);
      label.append(input, make('b', '', row.label), make('span', 'gen-prob', percent(p)),
        make('small', '', row.token + ' · ID ' + id + (path[inspect] === id ? ' · Originally appended' : '')), track);
      return label;
    }));
    const other = Math.max(0, 1 - choices.reduce((sum, [, p]) => sum + p, 0));
    get('generation-coverage').textContent = 'All other tokens together have ' + percent(other) + ' probability.';
    get('candidate-reason-note').hidden = !choices.some(([id]) => lookup.byId(id).category === 'chief_complaint');
  }

  function showLive(status = '') {
    get('generation-live-copy').textContent = 'Continue from this exact sequence with the 26.4 MB SEEK-T checkpoint. Your browser computes each new decision locally.';
    get('generation-live-state').textContent = status || liveError;
    get('generation-connect').hidden = pending;
    get('generation-connect').textContent = liveError ? 'Retry loading SEEK-T' : 'Load SEEK-T and continue';
    get('generation-cancel').hidden = !pending;
    get('generation-file-options').hidden = pending;
  }
  function fail(message) {
    stopWork();
    checkpointFile = null;
    liveError = message;
    showLive();
  }
  function score() {
    const node = steps[inspect];
    pending = true;
    liveEnabled = true;
    liveError = '';
    showLive('Preparing SEEK-T…');
    try {
      worker ??= new Worker(new URL('./generation-worker.js', import.meta.url), {type:'module'});
      const currentWorker = worker;
      worker.onmessage = ({data}) => {
        if (worker !== currentWorker || !pending) return;
        if (data.type === 'loading') {
          showLive('Loading model · ' + Math.round(data.loaded / data.total * 100) + '%');
        } else if (data.type === 'scoring') {
          showLive('Scoring the current sequence…');
        } else if (data.type === 'error') {
          fail(data.message);
        } else if (data.type === 'choices') {
          pending = false;
          node.choices = data.choices;
          refresh();
          get('generation-status').textContent = 'Next-token choices ready for step ' + (inspect + 1) + '.';
        }
      };
      worker.onerror = () => { if (worker === currentWorker) fail('The model worker stopped. Retry or use the downloaded checkpoint.'); };
      worker.onmessageerror = worker.onerror;
      worker.postMessage({type:'score', ids:history.prompt.concat(path.slice(0, inspect)), temperature:tree.temperature, file:checkpointFile});
    } catch (error) {
      fail('Could not start SEEK-T. ' + error.message);
    }
  }

  function choose(id, sampled) {
    selected = id;
    diagram();
    get('candidate-list').querySelector('input[value="' + id + '"]').checked = true;
    get('generation-append').disabled = path[inspect] === id;
    const message = (sampled ? 'Sampled ' : 'Selected ') + lookup.byId(id).label + '.';
    get('draw-description').textContent = inspect === path.length ? message + ' Append it to continue.' :
      path[inspect] === id ? message + ' This is the original branch.' : message + ' Starting here replaces the later tokens in this continuation.';
    get('generation-status').textContent = get('draw-description').textContent;
  }
  function pickFromDiagram(i, id) {
    inspectAt(i);
    choose(id, false);
    get('generation-step').focus();
  }
  function inspectAt(i) {
    if (pending && inspect !== i) stopWork();
    inspect = i;
    selected = path[i] ?? null;
    pageNear(Math.min(i, decisionCount() - 1));
    refresh();
  }
  function tip(message) {
    inspectAt(path.length);
    get('generation-step').focus({preventScroll:true});
    get('generation-status').textContent = message;
  }
  selector.addEventListener('change', selectCase);
  get('candidate-list').addEventListener('change', e => choose(Number(e.target.value), false));
  get('generation-draw').addEventListener('click', () => {
    const choices = steps[inspect].choices;
    let remainder = Math.random() * choices.reduce((sum, [, p]) => sum + p, 0);
    for (const [id, p] of choices) {
      remainder -= p;
      if (remainder < 0) return choose(id, true);
    }
    choose(choices.at(-1)[0], true);
  });
  get('generation-append').addEventListener('click', () => {
    if (selected === null || !steps[inspect].choices || selected === path[inspect]) return;
    const node = steps[inspect];
    if (!node.children.has(selected)) node.children.set(selected, makeStep());
    path.length = inspect;
    steps.length = inspect + 1;
    path.push(selected);
    steps.push(node.children.get(selected));
    tip('Appended ' + lookup.byId(selected).label + '.');
  });
  get('generation-undo').addEventListener('click', () => {
    if (pending) stopWork();
    steps.pop();
    const previous = path.pop();
    tip('Removed ' + lookup.byId(previous).label + '.');
  });
  get('generation-reset').addEventListener('click', () => {
    selectCase();
    get('generation-status').textContent = 'Restored the starting history.';
  });
  get('return-latest').addEventListener('click', () => tip('Returned to the latest step.'));
  get('trace-earlier').addEventListener('click', () => { first = Math.max(0, first - STEPS_PER_PAGE); diagram(); });
  get('trace-later').addEventListener('click', () => { first += STEPS_PER_PAGE; diagram(); });
  get('trace-jump').addEventListener('change', e => {
    const n = e.target.valueAsNumber;
    if (Number.isInteger(n) && n >= 1 && n <= decisionCount()) inspectAt(n - 1);
    else e.target.value = Math.min(inspect + 1, decisionCount());
  });
  get('generation-connect').addEventListener('click', score);
  get('generation-cancel').addEventListener('click', () => {
    stopWork();
    showLive('Loading or scoring cancelled. Your choices are saved on this page.');
  });
  get('generation-file').addEventListener('change', e => {
    const file = e.target.files[0];
    if (!file) return;
    e.target.value = '';
    if (file.size !== MODEL.bytes) return fail('This file has a different size from the released SEEK-T checkpoint.');
    checkpointFile = file;
    score();
  });
  window.addEventListener('pagehide', () => { if (pending) { stopWork(); showLive(); } });
  selectCase();
  get('generation-lab').hidden = false;
  get('generation-loading').hidden = true;
}

Promise.all([asset('cases.json'), asset('generation-paths.json'), asset('tokenizer-lookup.json')])
  .then(([tutorial, tree, dictionary]) => start(tutorial, tree, dictionary))
  .catch(() => { get('generation-loading').textContent = 'The sampling data could not be loaded. Reload the page to try again.'; });
