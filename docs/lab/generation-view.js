import { decodeEvents } from './decode.js';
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

// Layout shows sequence order and the available branches. Heights carry no probability.
function drawBranches(prompt, path, choices, selected) {
  const graph = get('generation-branch');
  function element(tag, attributes, text) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    graph.append(node);
    return node;
  }
  graph.replaceChildren();
  const caption = choices ? 'Recent input tokens and three possible next tokens' : 'Final tokens in your generated trajectory';
  get('generation-branch-caption').textContent = caption;
  element('title', {id:'gen-branch-title'}, caption);
  const colors = ['#a4e1ba', '#89c7ed', '#ffac87'];
  const input = [...prompt, ...path].slice(-4);
  const join = choices ? 154 : 242;
  const first = 12;
  element('line', {x1:first, x2:join, y1:41, y2:41, stroke:'#b8d6c7', 'stroke-width':2});
  input.forEach((id, i) => {
    const x = first + i * (join - first) / (input.length - 1);
    element('circle', {cx:x, cy:41, r:i === input.length - 1 ? 5 : 3.5, fill:i < input.length - path.length ? '#e8eedb' : '#a4e1ba'});
    element('text', {x, y:61, fill:'#c7dbd4', 'text-anchor':'middle'}, String(id));
  });
  for (const [i, [id]] of (choices || []).entries()) {
    const y = 13 + i * 28;
    const color = colors[i];
    const active = id === selected;
    element('path', {d:'M154 41 C195 41 205 ' + y + ' 253 ' + y, fill:'none', stroke:color, 'stroke-width':active ? 3.7 : 1.8});
    element('circle', {cx:253, cy:y, r:active ? 5 : 3.6, fill:active ? color : '#15353f', stroke:color, 'stroke-width':1.6});
    element('text', {x:264, y:y + 4, fill:color}, 'ID ' + id + (active ? ' ✓' : ''));
  }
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
  let history;
  let path = [];
  let selected = null;
  let choices;

  function selectCase() {
    history = cases.get(selector.value);
    path = [];
    get('history-summary').textContent = history.description;
    get('history-toggle').textContent = 'Inspect the ' + history.prompt.length + ' input tokens';
    get('history-tokens').replaceChildren(...history.prompt.map(id => {
      const row = lookup.byId(id);
      const item = make('li', '', row.label);
      item.append(make('code', '', row.token));
      return item;
    }));
    get('history-toggle').parentElement.open = false;
    render();
  }

  function render() {
    selected = null;
    choices = tree.cases[history.id].nodes[path.join('.')];
    drawBranches(history.prompt, path, choices, selected);
    const length = history.prompt.length + path.length;
    get('context-length').textContent = length + ' tokens';
    get('generation-tokens').replaceChildren(...path.map((id, i) => {
      const row = lookup.byId(id);
      const item = make('li');
      item.append(make('span', 'gen-step-label', String(history.prompt.length + i + 1)),
        make('strong', '', row.label), make('code', 'gen-token-code', row.token));
      return item;
    }));
    get('sequence-empty').hidden = path.length !== 0;
    get('generation-reset').disabled = !path.length;
    get('generation-undo').disabled = !path.length;
    get('step-position').textContent = choices
      ? 'Step ' + (path.length + 1) + ' of ' + tree.depth + ' · Predict token ' + (length + 1)
      : path.length + ' tokens appended';
    get('step-progress').replaceChildren(...Array.from({length:tree.depth}, (_, i) =>
      make('i', i < path.length ? 'is-done' : choices && i === path.length ? 'is-current' : '')));
    get('generation-step').textContent = choices ? 'Choose the next token' : 'Your generated trajectory';
    get('generation-choices').hidden = !choices;
    get('generation-finished').hidden = Boolean(choices);
    get('generation-append').disabled = true;
    get('draw-description').textContent = 'A draw weights these three choices in proportion to their displayed probabilities.';
    if (!choices) {
      get('generation-conclusion').textContent = tree.terminal.includes(path.at(-1))
        ? 'The selected token closes this patient’s timeline. Undo it to explore another outcome.'
        : 'You have reached the five-token limit of this guide. Undo a token to try a different branch.';
      get('decoded-result').replaceChildren(...decodeEvents(path, tutorial.vocabulary).map(e => make('li', '', e.label)));
      return;
    }
    get('candidate-list').replaceChildren(...choices.map(([id, p]) => {
      const row = lookup.byId(id);
      const label = make('label', 'gen-choice');
      const input = make('input');
      input.type = 'radio';
      input.name = 'candidate';
      input.value = id;
      const track = make('span', 'gen-prob-track');
      track.setAttribute('aria-hidden', 'true');
      const bar = make('span');
      bar.style.width = (100 * p) + '%';
      track.append(bar);
      label.append(input, make('b', '', row.label), make('span', 'gen-prob', percent(p)),
        make('small', '', row.token + ' · ID ' + id), track);
      return label;
    }));
    const other = Math.max(0, 1 - choices.reduce((s, [, p]) => s + p, 0));
    get('generation-coverage').textContent = 'All other tokens together have ' + percent(other) + ' probability.';
  }

  function choose(id, sampled) {
    selected = id;
    drawBranches(history.prompt, path, choices, selected);
    get('candidate-list').querySelector('input[value="' + id + '"]').checked = true;
    get('generation-append').disabled = false;
    const message = (sampled ? 'Sampled ' : 'Selected ') + lookup.byId(id).label + '. Append it to continue.';
    get('draw-description').textContent = message;
    get('generation-status').textContent = message;
  }

  function updated(message) {
    render();
    get('generation-step').focus({preventScroll:true});
    get('generation-status').textContent = message;
  }
  selector.addEventListener('change', () => {
    selectCase();
    get('generation-status').textContent = 'Starting from ' + history.title + '.';
  });
  get('candidate-list').addEventListener('change', e => choose(Number(e.target.value), false));
  get('generation-draw').addEventListener('click', () => {
    // A categorical draw restricted to the displayed top-k alternatives.
    let remainder = Math.random() * choices.reduce((s, [, p]) => s + p, 0);
    for (const [id, p] of choices) {
      remainder -= p;
      if (remainder < 0) return choose(id, true);
    }
    choose(choices.at(-1)[0], true);
  });
  get('generation-append').addEventListener('click', () => {
    if (selected === null) return;
    path.push(selected);
    updated('Appended ' + lookup.byId(selected).label + '.');
  });
  get('generation-undo').addEventListener('click', () => {
    const previous = path.pop();
    updated('Removed ' + lookup.byId(previous).label + '. Choose a different token at this position.');
  });
  get('generation-reset').addEventListener('click', () => {
    path = [];
    updated('Restored the starting history.');
  });
  selectCase();
  get('generation-lab').hidden = false;
  get('generation-loading').hidden = true;
}

Promise.all([asset('cases.json'), asset('generation-paths.json'), asset('tokenizer-lookup.json')])
  .then(([tutorial, tree, dictionary]) => start(tutorial, tree, dictionary))
  .catch(() => { get('generation-loading').textContent = 'The sampling data could not be loaded. Reload the page to try again.'; });
