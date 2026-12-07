import {describeToken} from './decode.js';

const at = id => document.getElementById(id);
const svgNS = 'http://www.w3.org/2000/svg';
const selected = {caseIndex: 0, block: 0, head: 2, query: 0, key: 0, coordinate: 0, mode: 'attention'};
let traces, tutorial;
const current = () => traces.cases[selected.caseIndex];
const raw = id => tutorial.vocabulary[id].token;
const nameOf = id => describeToken(id, tutorial.vocabulary).label;
const nameAt = position => nameOf(current().tokens[position]);
const percent = weight => weight > 0 && weight < 0.0005 ? '<0.05%' :
  new Intl.NumberFormat('en', {style: 'percent', maximumFractionDigits: 1}).format(weight);
const signed = n => (n > 0 ? '+' : '') + n.toFixed(4);
const rowWeights = () => current().attention[selected.block][selected.head][selected.query];

function tag(name, attributes = {}, text) {
  const node = document.createElementNS(svgNS, name);
  for (const [key, val] of Object.entries(attributes)) node.setAttribute(key, val);
  if (text !== undefined) node.textContent = text;
  return node;
}

function chartBase(width, height, description) {
  return tag('svg', {viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': description,
    'font-family': 'Instrument Sans,Arial,sans-serif', fill: '#314c48'});
}

function makeSelect(id, labels, chosen) {
  const el = at(id);
  el.replaceChildren(...labels.map((label, i) => new Option(label, String(i))));
  el.value = String(chosen);
}

function mix(rgbA, rgbB, fraction) {
  return 'rgb(' + rgbA.map((v, i) => Math.round(v + (rgbB[i] - v) * fraction)).join(',') + ')';
}

function heat(weight) {
  return mix([234, 240, 233], [0, 86, 76], weight);
}

function rowLabel(pos) {
  const entry = describeToken(current().tokens[pos], tutorial.vocabulary);
  const token = entry.token;
  const parts = token.split('//');
  if (entry.category === 'diagnosis' || entry.category === 'medication') return parts[0] + ' · ' + parts[2];
  if (entry.category === 'age_start') return 'Age / start year';
  if (entry.category === 'sex') return 'Sex · ' + parts[1];
  if (entry.category === 'race') return 'Race · ' + parts[1].toLowerCase();
  if (entry.category === 'time') return 'Time · ' + parts[1];
  if (entry.category === 'quantile') return 'Result bin · ' + token;
  return entry.label.replace(/^Specialty · /, '').replace(/^Patient timeline begins$/, 'Timeline begins');
}

function attentionMap() {
  const tokens = current().tokens;
  const weights = current().attention[selected.block][selected.head];
  const n = tokens.length, size = 20, left = 153, top = 37, edge = left + size * n;
  const svg = chartBase(edge + 14, top + size * n + 46,
    `Causal attention for block ${selected.block + 1}, head ${selected.head + 1}. Rows are query tokens, columns are source positions.`);
  const defs = tag('defs');
  const pattern = tag('pattern', {id: 'model-mask', width: 5, height: 5, patternUnits: 'userSpaceOnUse'});
  pattern.append(tag('rect', {width: 5, height: 5, fill: '#f4f4ee'}),
    tag('path', {d: 'M-1 1L1 -1 M0 5L5 0 M4 6L6 4', stroke: '#dedfd6', 'stroke-width': 0.7}));
  defs.append(pattern);
  svg.append(defs, tag('text', {x: 8, y: 15, 'font-size': 10, 'font-weight': 650}, 'QUERY TOKEN'),
    tag('text', {x: left, y: 15, 'font-size': 10, 'font-weight': 650}, 'SOURCE POSITION'));
  for (let i = 0; i < n; i++) {
    const y = top + i * size;
    const chosen = i === selected.query;
    if (chosen) svg.append(tag('rect', {x: 3, y, width: left - 6, height: size - 1, rx: 3, fill: '#d8eae1'}));
    svg.append(tag('text', {x: 9, y: y + 14, 'font-size': 9.5, fill: '#52655a'}, String(i + 1).padStart(2,'0')));
    let label = rowLabel(i);
    if (label.length > 21) label = label.slice(0, 20).trimEnd() + '…';
    const labelEl = tag('text', {x: 28, y: y + 14, 'font-size': 10.3, 'font-weight': chosen ? 700 : 450}, label);
    labelEl.append(tag('title', {}, nameAt(i)));
    svg.append(labelEl, tag('text', {x: left + (i + .5) * size, y: top - 6, 'font-size': 10,
      'font-weight': i === selected.key ? 750 : 500, 'text-anchor': 'middle'}, i + 1));
    for (let j = 0; j < n; j++) {
      const valid = j <= i;
      const tile = tag('rect', {x: left + j * size + .8, y: y + .8, width: size - 1.6, height: size - 1.6,
        rx: 1.3, fill: valid ? heat(weights[i][j]) : 'url(#model-mask)'});
      if (valid) {
        tile.classList.add('select-cell');
        tile.dataset.query = i;
        tile.dataset.key = j;
        tile.append(tag('title', {}, `Position ${i+1} → position ${j+1}: ${percent(weights[i][j])}`));
      }
      svg.append(tile);
    }
  }
  const y = top + selected.query * size;
  svg.append(tag('rect', {x: left - 1, y: y + .1, width: n * size + 1.5, height: size,
    fill: 'none', stroke: '#547c70', 'stroke-width': 1, 'pointer-events': 'none'}));
  svg.append(tag('rect', {x: left + selected.key * size + .8, y: y + .8, width: size - 1.6, height: size - 1.6,
    fill: 'none', rx: 1, stroke: '#bc612b', 'stroke-width': 3, 'pointer-events': 'none'}));
  const legendY = top + n * size + 15;
  svg.append(tag('text', {x: 9, y: legendY + 5, 'font-size': 10.1}, 'Attention weight'));
  for (let k = 0; k < 11; k++) svg.append(tag('rect', {x: left + k * 8, y: legendY - 4, width: 8, height: 8, fill: heat(k / 10)}));
  svg.append(tag('text', {x: left, y: legendY + 18, 'font-size': 10}, '0%'),
    tag('text', {x: left + 88, y: legendY + 18, 'text-anchor': 'end', 'font-size': 10}, '100%'));
  at('attention-map').replaceChildren(svg);
}

function rankedItem(left, value, click, detail) {
  const li = document.createElement('li');
  li.style.setProperty('--weight', (value * 100) + '%');
  const line = document.createElement('div'); line.className = 'rank-row';
  const title = document.createElement(click ? 'button' : 'span');
  title.textContent = left;
  if (click) { title.type = 'button'; title.addEventListener('click', click); }
  const num = document.createElement('span'); num.className = 'rank-value'; num.textContent = percent(value);
  line.append(title, num); li.append(line);
  if (detail) { const small = document.createElement('small'); small.textContent = detail; li.append(small); }
  return li;
}

function chooseStrongest() {
  const weights = rowWeights();
  selected.key = weights.indexOf(Math.max(...weights));
}

function renderAttention() {
  makeSelect('source', current().tokens.slice(0, selected.query + 1).map((_, i) => `${i + 1}. ${nameAt(i)}`), selected.key);
  const weights = rowWeights();
  const ranks = Array.from(weights, (weight, pos) => ({pos, weight})).sort((a,b) => b.weight - a.weight).slice(0,3);
  at('weight').textContent = percent(weights[selected.key]);
  at('weight-explanation').textContent = `At position ${selected.query + 1} (${nameAt(selected.query)}), this head assigns ${percent(weights[selected.key])} of its weight to position ${selected.key + 1} (${nameAt(selected.key)}).`;
  at('source-ranks').replaceChildren(...ranks.map(r => rankedItem(`${r.pos + 1}. ${nameAt(r.pos)}`, r.weight, () => {
    selected.key = r.pos; renderAttention(); at('source').focus();
  })));
  attentionMap();
}

function stateMap(vec, limit) {
  const left = 53, top = 28, size = 15;
  const svg = chartBase(317, 298, 'Signed values of the 256 coordinates of the selected token representation.');
  svg.append(tag('text', {x: left, y: 15, 'font-size': 10, 'font-weight': 650}, 'HIDDEN COORDINATES'));
  for (let r = 0; r < 16; r++) {
    svg.append(tag('text', {x: left - 7, y: top + (r + .74) * size, 'font-size': 9.5, 'text-anchor': 'end'}, r * 16 + 1));
    for (let c = 0; c < 16; c++) {
      const i = r * 16 + c, value = vec[i];
      const tile = tag('rect', {x: left + c * size + .4, y: top + r * size + .4, width: size - .8, height: size - .8,
        rx: 1, fill: mix([239,241,231], value < 0 ? [157,76,47] : [0,91,79], Math.min(1, Math.abs(value) / limit))});
      tile.classList.add('select-cell'); tile.dataset.coordinate = i;
      tile.append(tag('title', {}, `Coordinate ${i+1}: ${signed(value)}`)); svg.append(tile);
    }
  }
  const coord = selected.coordinate;
  svg.append(tag('rect', {x: left + (coord % 16) * size, y: top + Math.floor(coord / 16) * size,
    width: size, height: size, fill: 'none', stroke: '#233449', 'stroke-width': 2.5, 'pointer-events':'none'}));
  svg.append(tag('text', {x: left, y: 287, 'font-size': 10, fill:'#904329'}, '−' + limit.toFixed(3)),
    tag('text', {x: left + 120, y: 287, 'text-anchor':'middle', 'font-size':10}, '0'),
    tag('text', {x: left + 240, y: 287, 'text-anchor':'end', 'font-size':10, fill:'#005b4f'}, '+' + limit.toFixed(3)));
  at('state-map').replaceChildren(svg);
}

function renderState() {
  const {states} = current();
  const input = states[0][selected.query], output = states[selected.block+1][selected.query];
  const showInput = at('state-stage').value === 'input', vec = showInput ? input : output;
  // Keep both scales identical when toggling between input and this block.
  const limit = Math.max(...input.map(Math.abs), ...output.map(Math.abs));
  const dot = input.reduce((sum,v,i) => sum + v * output[i], 0);
  const cosine = dot / (Math.hypot(...input) * Math.hypot(...output));
  const k = selected.coordinate;
  at('coordinate').value = k + 1;
  at('coordinate-value').textContent = signed(vec[k]);
  at('state-explanation').textContent = `Coordinate ${k + 1} of “${nameAt(selected.query)}” at position ${selected.query + 1}, ${showInput ? 'before any decoder block' : 'after block ' + (selected.block + 1)}.`;
  at('base-value').textContent = signed(input[k]);
  at('block-value').textContent = signed(output[k]);
  at('cosine').textContent = cosine.toFixed(3);
  stateMap(vec, limit);
}

function render() {
  const c = current();
  at('block-title').textContent = 'Decoder block ' + (selected.block + 1);
  for (const button of at('blocks').children) button.setAttribute('aria-pressed', String(Number(button.dataset.block) === selected.block));
  for (const button of document.querySelectorAll('[data-mode]')) button.setAttribute('aria-pressed', String(button.dataset.mode === selected.mode));
  const attention = selected.mode === 'attention';
  at('attention-mode').hidden = !attention;
  at('state-mode').hidden = attention;
  at('interpretation').textContent = attention
    ? 'Weights sum to 100% across accessible positions within one head. They describe how this head mixes value vectors. Clinical importance and the causal effect of an event require separate evidence.'
    : 'Cosine compares all 256 dimensions with the original embedding (1 means the same direction). A coordinate has no predefined clinical meaning. Each block output is shown before the final RMS normalization.';
  if (attention) renderAttention(); else renderState();
  at('position').value = String(selected.query);
  const predictions = c.topNext[selected.query];
  at('next-description').textContent = `SEEK-T has read this synthetic history through “${nameAt(selected.query)}” (position ${selected.query + 1}). The bars show its three most likely entries for the next position at temperature 1.`;
  at('visit-reason-note').hidden = !predictions.some(([id]) => tutorial.vocabulary[id].category === 'chief_complaint');
  at('predictions').replaceChildren(...predictions.map(([id, value]) => rankedItem(nameOf(id), value, null, raw(id))));
  const other = Math.max(0, 1 - predictions.reduce((sum, [, value]) => sum + value, 0));
  at('other-predictions').textContent = 'All other tokens together · ' + percent(other);
  const next = c.tokens[selected.query + 1] ?? tutorial.cases.find(t => t.id === c.id).observed[0];
  at('recorded-token').parentElement.hidden = next === undefined;
  at('recorded-token').textContent = next === undefined ? '' : nameOf(next);
}

function selectHistory(index, position) {
  selected.caseIndex = index;
  const length = current().tokens.length;
  selected.query = Number.isInteger(position) && position >= 1 && position <= length ? position - 1 : length - 1;
  chooseStrongest();
  makeSelect('position', current().tokens.map((_,i) => `${i + 1}. ${nameAt(i)}`), selected.query);
  render();
}

function setup() {
  const arch = traces.architecture;
  const params = new URLSearchParams(location.search);
  const requested = traces.cases.findIndex(c => c.id === params.get('history'));
  selected.caseIndex = Math.max(0, requested);
  makeSelect('history', traces.cases.map(c => tutorial.cases.find(t => t.id === c.id).title), selected.caseIndex);
  makeSelect('head', Array.from({length:arch.heads}, (_,i) => 'Head ' + (i+1)), selected.head);
  for (let i = 0; i < arch.blocks; i++) {
    const button = document.createElement('button');
    button.type='button'; button.dataset.block = i; button.textContent = String(i+1);
    button.setAttribute('aria-label','Inspect decoder block ' + (i+1));
    button.addEventListener('click', () => {selected.block = i; chooseStrongest(); render();});
    at('blocks').append(button);
  }
  at('history').addEventListener('change', e => selectHistory(Number(e.target.value)));
  at('head').addEventListener('change', e => {selected.head = Number(e.target.value); chooseStrongest(); render();});
  at('position').addEventListener('change', e => {selected.query = Number(e.target.value); chooseStrongest(); render();});
  at('source').addEventListener('change', e => {selected.key = Number(e.target.value); renderAttention();});
  at('coordinate').addEventListener('change', e => {
    const index = Number(e.target.value);
    if (Number.isInteger(index) && index >= 1 && index <= arch.hidden) selected.coordinate = index - 1;
    renderState();
  });
  at('state-stage').addEventListener('change', renderState);
  for (const button of document.querySelectorAll('[data-mode]')) button.addEventListener('click', () => {selected.mode = button.dataset.mode; render();});
  at('attention-map').addEventListener('click', e => {
    const target = e.target.closest('[data-query]');
    if (!target) return;
    selected.query = Number(target.dataset.query); selected.key = Number(target.dataset.key); render();
  });
  at('state-map').addEventListener('click', e => {
    const target = e.target.closest('[data-coordinate]');
    if (target) {selected.coordinate = Number(target.dataset.coordinate); renderState();}
  });
  selectHistory(selected.caseIndex, requested >= 0 ? Number(params.get('position')) : undefined);
  at('model-status').hidden = true; at('inspector').hidden = false;
}

async function init() {
  try {
    const data = await Promise.all(['./model-inspector.json','./cases.json'].map(async path => {
      const res = await fetch(new URL(path, import.meta.url));
      if (!res.ok) throw new Error('Could not load ' + path);
      return res.json();
    }));
    [traces,tutorial] = data;
    if (traces.revision !== tutorial.model.revision || traces.weightsSha256 !== tutorial.model.sha256 ||
        traces.cases.some(c => JSON.stringify(c.tokens) !== JSON.stringify(tutorial.cases.find(t => t.id === c.id)?.prompt))) {
      throw new Error('Trace and tutorial revisions differ.');
    }
    setup();
  } catch (error) {
    console.error(error);
    at('model-status').textContent = 'The model traces could not be loaded. ';
    const retry = document.createElement('button'); retry.textContent = 'Try again'; retry.type = 'button';
    retry.addEventListener('click', () => location.reload()); at('model-status').append(retry);
  }
}
init();
