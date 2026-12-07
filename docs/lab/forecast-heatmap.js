// Token positions are true model draws. Elapsed time and clinical event spans
// come from the same matcher used for the five patient-level estimates.
const marks = {
  ed: ['E', 'ED revisit'], inpatient: ['H', 'Hospital admission'],
  ambulatory: ['A', 'Ambulatory visit'], a1c: ['G', 'A1c measurement'],
  sinusitis: ['S', 'Chronic sinusitis'],
};
const daySeconds = 86400;

function node(tag, value, className) {
  const item = document.createElement(tag);
  if (value != null) item.textContent = value;
  if (className) item.className = className;
  return item;
}

function button(label, title) {
  const control = node('button', label);
  control.type = 'button';
  if (title) control.setAttribute('aria-label', title);
  return control;
}

let language;
function loadLanguage() {
  if (!language) {
    language = Promise.all([
      fetch(new URL('./cases.json', import.meta.url)).then(response => {
        if (!response.ok) throw new Error('Could not load the released vocabulary.');
        return response.json();
      }),
      import('./decode.js'),
    ]).then(([data, decoder]) => ({ vocabulary: data.vocabulary, describeToken: decoder.describeToken }))
      .catch(error => { language = null; throw error; });
  }
  return language;
}

async function loadAsset(patientId) {
  const [adapter, terms] = await Promise.all([import('./forecast-tokens.js'), loadLanguage()]);
  return { trace: await adapter.loadForecastTokens(patientId), ...terms };
}

function plural(n, singular) {
  return `${n} ${singular}${n === 1 ? '' : 's'}`;
}

function approximateTime(seconds) {
  if (seconds === 0) return 'At discharge';
  if (seconds < 3600) return 'About ' + plural(Math.round(seconds / 60), 'minute') + ' after discharge';
  if (seconds < daySeconds) return 'About ' + Number((seconds / 3600).toFixed(1)) + ' hours after discharge';
  return 'About ' + Number((seconds / daySeconds).toFixed(2)) + ' days after discharge';
}

function prepare(patient, trace, vocabulary, tasks) {
  if (trace.patientId !== patient.id || trace.draws.length !== patient.runs.length) {
    throw new Error('Saved paths differ from the selected forecasts.');
  }
  const allowed = new Set(tasks.map(task => task.key));
  const draws = trace.draws.map((draw, row) => {
    const length = draw.tokenIds.length;
    if (!length || length !== draw.elapsedSeconds.length || length !== patient.runs[row].tokens) {
      throw new Error('Saved path length mismatch.');
    }
    const events = draw.events.filter(event => allowed.has(event.key));
    const spanAt = new Array(length);
    for (let col = 0; col < length; col++) {
      if (!vocabulary[draw.tokenIds[col]] || !Number.isFinite(draw.elapsedSeconds[col]) || draw.elapsedSeconds[col] < 0) {
        throw new Error('Unknown token or time in saved path.');
      }
    }
    for (const event of events) {
      if (!Number.isInteger(event.start) || !Number.isInteger(event.end) ||
          event.start < 0 || event.start > event.end || event.end >= length) throw new Error('Invalid event span.');
      for (let col = event.start; col <= event.end; col++) spanAt[col] = event;
    }
    return { ...draw, events, spanAt };
  });
  return { draws, maxLength: Math.max(...draws.map(draw => draw.tokenIds.length)) };
}

// Returning an update function keeps selection in this component. The caller
// can reuse the same mounted grid when the patient or horizon changes.
export function mountForecastHeatmap(host, data, loader = loadAsset, onSource = () => {}, localOptions = {}) {
  const root = node('section', null, 'mh');
  const title = node('h3', 'Every draw, token by token');
  title.id = 'mh-title';
  root.setAttribute('aria-labelledby', title.id);
  root.append(title, node('p', 'Each row is one sampled future. A column is the next token position in that draw. The same position can fall on different days across draws.', 'mh-intro'));
  const state = node('div', null, 'mh-state');
  state.setAttribute('role', 'status');
  const body = node('div');
  body.hidden = true;
  const sourceBar = node('div', null, 'mh-source-bar');
  sourceBar.hidden = true;
  root.append(state, sourceBar, body);
  host.replaceChildren(root);

  let patient, horizon, seq = 0, paths = null, terms, describe, occurrences = [];
  let filter = 'all', row = 0, col = 0, page = 0;
  let activeCell, disposeFallback, displayedRuns;
  let sourceMode = 'archive';
  const pageSize = globalThis.matchMedia?.('(max-width: 36rem)').matches ? 12 : 24;
  const labels = new Map(data.tasks.map(task => [task.key, task.label]));

  const filterBar = node('div', null, 'mh-filters');
  filterBar.setAttribute('role', 'group');
  filterBar.setAttribute('aria-label', 'Highlight outcomes');
  const controls = new Map();
  for (const key of ['all', ...labels.keys()]) {
    const chip = button(key === 'all' ? 'All outcomes' : marks[key][1]);
    if (key !== 'all') {
      const swatch = node('i', marks[key][0], 'mh-swatch mh-' + key);
      swatch.setAttribute('aria-hidden', 'true');
      chip.prepend(swatch);
    }
    chip.setAttribute('aria-pressed', String(key === 'all'));
    chip.addEventListener('click', () => {
      filter = key;
      for (const [id, control] of controls) control.setAttribute('aria-pressed', String(id === filter));
      if (!paths) return;
      refreshMatches();
      if (occurrences.length && key !== 'all') {
        const first = occurrences[0];
        row = first.row; col = first.start; page = Math.floor(col / pageSize);
      }
      renderWindow();
    });
    controls.set(key, chip);
    filterBar.append(chip);
  }
  const nav = node('div', null, 'mh-nav');
  const rangeLabel = node('label', 'Token positions ');
  const range = node('select');
  rangeLabel.append(range);
  range.addEventListener('change', () => {
    page = Number(range.value); col = page * pageSize;
    renderWindow();
  });
  const jump = node('div', null, 'mh-jump');
  const previous = button('←', 'Previous outcome occurrence');
  const next = button('→', 'Next outcome occurrence');
  previous.title = 'Previous outcome occurrence'; next.title = 'Next outcome occurrence';
  previous.addEventListener('click', () => jumpMatch(-1));
  next.addEventListener('click', () => jumpMatch(1));
  const matchCount = node('span', '', 'mh-match-count');
  jump.append(matchCount, previous, next);
  nav.append(rangeLabel, jump);
  const legend = node('div', null, 'mh-legend');
  for (const [kind, text] of [['ordinary', 'Other token'], ['later', 'Beyond horizon'], ['ended', 'Draw ended']]) {
    const item = node('span', text);
    item.prepend(node('i', '', 'mh-mini mh-' + kind));
    legend.append(item);
  }

  const scroll = node('div', null, 'mh-scroll');
  const table = node('table', null, 'mh-grid');
  table.style.setProperty('--window', pageSize);
  table.setAttribute('role', 'grid');
  table.setAttribute('aria-label', 'Generated token positions by sampled draw');
  table.setAttribute('aria-readonly', 'true');
  const instructions = node('p', 'Select a square to read its event. Scroll for more draws, or use the arrow keys to explore. Page Up and Page Down move between token windows.', 'mh-keys');
  instructions.id = 'mh-keys';
  table.setAttribute('aria-describedby', instructions.id);
  scroll.append(table);
  const readout = node('div', null, 'mh-readout');
  readout.setAttribute('role', 'status');
  readout.setAttribute('aria-atomic', 'true');
  const inspect = node('div', null, 'mh-inspection');
  const chart = node('div', null, 'mh-chart');
  chart.append(scroll, legend);
  inspect.append(readout, chart);
  body.append(filterBar, nav, instructions, inspect);

  function refreshMatches() {
    occurrences = [];
    for (const [r, draw] of paths.draws.entries()) {
      for (const event of draw.events) {
        const at = draw.elapsedSeconds[event.start];
        if (at > 0 && at <= horizon * daySeconds && (filter === 'all' || filter === event.key)) {
          occurrences.push({ ...event, row: r });
        }
      }
    }
    occurrences.sort((a, b) => a.start - b.start || a.row - b.row);
    matchCount.textContent = plural(occurrences.length, 'occurrence') + ' by day ' + horizon;
    previous.disabled = next.disabled = !occurrences.length;
  }

  function jumpMatch(direction) {
    if (!occurrences.length) return;
    const onSpan = paths.draws[row].spanAt[col];
    const start = onSpan?.start ?? col;
    const index = direction > 0
      ? occurrences.findIndex(hit => hit.start > start || (hit.start === start && hit.row > row))
      : occurrences.findLastIndex(hit => hit.start < start || (hit.start === start && hit.row < row));
    const hit = occurrences[index < 0 ? (direction > 0 ? 0 : occurrences.length - 1) : index];
    move(hit.row, hit.start, false);
  }

  function stateAt(r, c) {
    const draw = paths.draws[r];
    if (c >= draw.tokenIds.length) return 'ended';
    if (draw.elapsedSeconds[c] > horizon * daySeconds) return 'later';
    const event = draw.spanAt[c];
    if (event && (filter === 'all' || filter === event.key)) return event.key;
    return 'ordinary';
  }

  function renderReadout() {
    const draw = paths.draws[row], position = col + 1;
    readout.replaceChildren(node('p', `Draw ${row + 1} · Token ${position}`, 'mh-location'));
    if (col >= draw.tokenIds.length) {
      readout.append(node('h4', 'Draw ended'), node('p', `This draw ended after ${plural(draw.tokenIds.length, 'generated token')}.`));
    } else {
      const id = draw.tokenIds[col], { token } = terms[id];
      const description = describe(id, terms);
      const event = draw.spanAt[col];
      const timing = approximateTime(draw.elapsedSeconds[col]);
      const beyond = draw.elapsedSeconds[col] > horizon * daySeconds;
      const outcome = event && !beyond ? labels.get(event.key) : null;
      readout.append(node('h4', description.label));
      if (description.detail && description.detail !== token) readout.append(node('p', description.detail));
      const raw = node('p', null, 'mh-token-id');
      raw.append(node('code', token), node('span', 'ID ' + id));
      readout.append(raw);
      let detail = timing + '.';
      if (beyond) detail += ' This position falls beyond the selected horizon.';
      if (outcome) {
        detail += ' Counts toward ' + outcome.toLowerCase() + '.';
        if (event.end > event.start) detail += ` Positions ${event.start + 1}–${event.end + 1} encode one occurrence.`;
      }
      readout.append(node('p', detail));
    }
    const statuses = data.tasks.map(task => [task.label, data.classify(displayedRuns[row], task.key, horizon).status]);
    const hits = statuses.filter(([, status]) => status === 'present').map(([label]) => label);
    const unresolved = statuses.filter(([, status]) => status === 'unknown').length;
    const contribution = hits.length ? 'Outcomes in this draw · ' + hits.join(' · ') + '.' : 'No tracked outcome occurred during the available follow-up within this horizon.';
    readout.append(node('p', contribution + (unresolved ? ' ' + plural(unresolved, 'outcome') + ' unresolved.' : ''), 'mh-contribution'));
  }

  function renderWindow() {
    const first = page * pageSize, last = Math.min(first + pageSize, paths.maxLength);
    range.value = String(page);
    table.replaceChildren();
    table.setAttribute('aria-rowcount', String(paths.draws.length + 1));
    table.setAttribute('aria-colcount', String(paths.maxLength + 1));
    const headers = table.createTHead().insertRow();
    headers.setAttribute('aria-rowindex', '1');
    const corner = node('th', 'Draw'); corner.scope = 'col'; headers.append(corner);
    for (let c = first; c < last; c++) {
      const th = node('th');
      th.scope = 'col'; th.setAttribute('aria-colindex', String(c + 2));
      th.setAttribute('aria-label', 'Token position ' + (c + 1));
      if (c === first || c === last - 1 || ((c + 1) % 4 === 0 && last - c > 2 && c - first > 1)) th.append(node('span', String(c + 1)));
      headers.append(th);
    }
    const tbody = table.createTBody();
    for (const [r, draw] of paths.draws.entries()) {
      const tr = tbody.insertRow(); tr.setAttribute('aria-rowindex', String(r + 2));
      const rh = node('th', String(r + 1).padStart(2,'0'));
      rh.scope = 'row'; rh.setAttribute('aria-label', 'Draw ' + (r + 1)); tr.append(rh);
      for (let c = first; c < last; c++) {
        const td = tr.insertCell();
        td.setAttribute('role', 'gridcell');
        td.setAttribute('aria-colindex', String(c + 2));
        td.dataset.row = String(r); td.dataset.col = String(c);
        const kind = stateAt(r, c), chosen = r === row && c === col;
        td.className = 'mh-cell mh-' + kind;
        td.tabIndex = chosen ? 0 : -1;
        td.setAttribute('aria-selected', String(chosen));
        if (chosen) activeCell = td;
        const char = marks[kind]?.[0];
        if (char) td.textContent = draw.spanAt[c].start === c ? char : '·';
        const tokenName = c < draw.tokenIds.length ? describe(draw.tokenIds[c], terms).label : 'draw ended';
        const meaning = labels.get(kind) || (kind === 'later' ? 'beyond horizon' : '');
        const cellLabel = `Draw ${r + 1}, position ${c + 1}, ${tokenName}${meaning ? ', ' + meaning : ''}`;
        td.setAttribute('aria-label', cellLabel);
        td.title = cellLabel;
      }
    }
    renderReadout();
    keepCellInGrid();
  }

  // Reveal the active square inside its scrolling grid without moving the page
  // away from an outcome filter or a navigation button.
  function keepCellInGrid() {
    if (!activeCell || !scroll.clientHeight) return;
    const bounds = scroll.getBoundingClientRect(), cell = activeCell.getBoundingClientRect();
    const top = bounds.top + table.tHead.offsetHeight + 2;
    const bottom = bounds.top + scroll.clientHeight - 2;
    if (cell.top < top) scroll.scrollTop += cell.top - top;
    else if (cell.bottom > bottom) scroll.scrollTop += cell.bottom - bottom;
    if (cell.left < bounds.left) scroll.scrollLeft += cell.left - bounds.left;
    else if (cell.right > bounds.left + scroll.clientWidth) scroll.scrollLeft += cell.right - bounds.left - scroll.clientWidth;
  }

  function move(nextRow, nextCol, focus) {
    row = Math.max(0, Math.min(paths.draws.length - 1, nextRow));
    col = Math.max(0, Math.min(paths.maxLength - 1, nextCol));
    if (Math.floor(col / pageSize) !== page) {
      page = Math.floor(col / pageSize);
      renderWindow();
    } else {
      activeCell.tabIndex = -1; activeCell.setAttribute('aria-selected', 'false');
      activeCell = table.tBodies[0].rows[row].cells[col - page * pageSize + 1];
      activeCell.tabIndex = 0; activeCell.setAttribute('aria-selected', 'true');
      renderReadout();
      keepCellInGrid();
    }
    if (focus) activeCell.focus();
  }

  table.addEventListener('click', event => {
    const td = event.target.closest('[role="gridcell"]');
    if (td) move(Number(td.dataset.row), Number(td.dataset.col), true);
  });
  table.addEventListener('keydown', event => {
    if (event.altKey || event.metaKey || event.shiftKey) return;
    const dest = {
      ArrowLeft: [row, col - 1], ArrowRight: [row, col + 1], ArrowUp: [row - 1, col], ArrowDown: [row + 1, col],
      Home: [event.ctrlKey ? 0 : row, 0], End: [event.ctrlKey ? paths.draws.length - 1 : row, paths.maxLength - 1],
      PageUp: [row, col - pageSize], PageDown: [row, col + pageSize],
    }[event.key];
    if (dest) { event.preventDefault(); move(...dest, true); }
  });

  function render(reset) {
    if (reset) {
      page = row = col = 0;
      range.replaceChildren();
      for (let i = 0; i * pageSize < paths.maxLength; i++) {
        range.append(new Option(`${i * pageSize + 1}–${Math.min((i + 1) * pageSize, paths.maxLength)}`, String(i)));
      }
    }
    refreshMatches();
    if (reset && occurrences.length && occurrences[0].start < pageSize) {
      row = occurrences[0].row; col = occurrences[0].start;
    }
    state.hidden = true; body.hidden = false;
    renderWindow();
  }

  function accept(asset) {
    const runs = asset.runs ?? patient.runs;
    const prepared = prepare({ ...patient, runs }, asset.trace, asset.vocabulary, data.tasks);
    paths = prepared; terms = asset.vocabulary; describe = asset.describeToken; displayedRuns = runs;
    sourceMode = asset.mode ?? 'archive';
    disposeFallback?.(); disposeFallback = null;
    sourceBar.hidden = sourceMode === 'archive';
    sourceBar.replaceChildren();
    if (!sourceBar.hidden) {
      const label = sourceMode === 'fresh'
        ? `Fresh browser sample · Seed ${asset.seed}. The heatmap and patient estimates use these 32 new draws.`
        : 'Local trace file · Draw lengths, event clocks and outcomes match the archived summaries.';
      const restore = button('Return to archived summary');
      restore.addEventListener('click', () => {
        paths = null; displayedRuns = patient.runs; sourceMode = 'archive';
        onSource(null);
        showFallback(seq);
      });
      sourceBar.append(node('p', label), restore);
    }
    render(true);
    if (sourceMode !== 'archive') onSource({ patientId:patient.id, runs, mode:sourceMode, seed:asset.seed });
  }

  async function showFallback(request) {
    paths = null; body.hidden = sourceBar.hidden = true; state.hidden = false;
    state.removeAttribute('role'); state.textContent = 'Loading local options…';
    try {
      const {mountForecastFallback} = await import('./forecast-local-view.js');
      if (request !== seq) return;
      disposeFallback?.();
      disposeFallback = mountForecastFallback(state, {
        ...localOptions, patient, language:localOptions.language ?? loadLanguage,
        onRetry: () => loadSaved(),
        onResult: asset => { if (request === seq) accept(asset); },
      });
    } catch {
      if (request !== seq) return;
      const retry = button('Retry saved paths');
      retry.addEventListener('click', loadSaved, {once:true});
      const guide = node('a', 'Reproduce the token traces');
      guide.href = 'https://github.com/eotles/SEEK-release/blob/main/docs/project-page.md#forecast-experiments';
      state.replaceChildren(node('p', 'The archived estimates are available. Token details could not be loaded.'), retry, guide);
    }
  }

  async function loadSaved() {
    const request = ++seq;
    disposeFallback?.(); disposeFallback = null;
    paths = null; body.hidden = sourceBar.hidden = true; state.hidden = false;
    state.setAttribute('role', 'status');
    state.textContent = 'Loading generated tokens…';
    try {
      const asset = await loader(patient.id);
      if (request === seq) accept(asset);
    } catch {
      if (request === seq) await showFallback(request);
    }
  }

  async function update(nextPatient, nextHorizon) {
    const changed = patient?.id !== nextPatient.id;
    patient = nextPatient; horizon = nextHorizon;
    if (!changed) { if (paths) render(false); return; }
    displayedRuns = patient.runs;
    sourceMode = 'archive';
    await loadSaved();
  }
  function highlight(key) {
    const chip = controls.get(key);
    if (!chip) return;
    chip.click();
    if (paths) chip.focus();
  }
  return { update, highlight };
}
