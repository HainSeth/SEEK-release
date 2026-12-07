import { decodeEvents, describeToken } from './decode.js';

const SVG = 'http://www.w3.org/2000/svg';
const HISTORY = 'history';
const COLORS = ['#9ce7bd', '#88c8fc', '#ffac96'];
const LAYOUT_KEY = 'seek.trajectory-map.layout.v1';
let instance = 0;

function svg(tag, attributes, content) {
  const element = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (content !== undefined) element.textContent = content;
  return element;
}

// A trie keeps identical token prefixes together. Leaf order determines only the
// vertical arrangement. The horizontal distance between any two tokens is fixed.
function layout(paths, midpoint, rowHeight) {
  const node = () => ({ children: new Map(), ends: [], lanes: [], y: midpoint, slope: 0 });
  const root = node();
  const routes = new Map();
  for (const path of paths) {
    let current = root;
    const route = [current];
    for (const id of path.ids) {
      if (!current.children.has(id)) current.children.set(id, node());
      current = current.children.get(id);
      route.push(current);
    }
    current.ends.push(path.key);
    routes.set(path.key, route);
  }

  const order = [];
  function orderLeaves(current) {
    for (const child of current.children.values()) orderLeaves(child);
    for (const key of current.ends) order.push(key);
  }
  orderLeaves(root);
  for (const [index, key] of order.entries()) {
    const y = midpoint + (index - (order.length - 1) / 2) * rowHeight;
    for (const current of routes.get(key)) current.lanes.push(y);
  }
  function setHeights(current, depth) {
    for (const child of current.children.values()) {
      const target = (Math.min(...child.lanes) + Math.max(...child.lanes)) / 2;
      // A gentle sweep separates the lanes. It has no quantitative meaning.
      // Compute it on the shared node so matching sequences trace the same curve.
      const lane = (target - midpoint) / rowHeight;
      const sweep = rowHeight * 0.23 * Math.sin(depth * 0.32 + lane * 1.15);
      child.y = current.y + (target + sweep - current.y) * 0.2;
      child.slope = child.y - current.y;
      setHeights(child, depth + 1);
    }
  }
  setHeights(root, 1);
  return routes;
}

function chartPaths(paths) {
  const recorded = paths.filter((path) => path.source === 'recorded');
  const live = paths.filter((path) => path.source === 'browser');
  const observed = paths.find((path) => path.source === 'observed');
  return [
    ...recorded.map((path, i) => ({
      ...path,
      short: String.fromCharCode(65 + i),
      color: COLORS[i % COLORS.length],
    })),
    ...live.map((path, index) => ({
      ...path,
      short: path.short ?? `L${index + 1}`,
      color: path.color ?? `hsl(${(277 + index * 137.508) % 360} 72% 78%)`,
    })),
    ...(observed ? [{ ...observed, short: 'O', color: '#f1d390' }] : []),
  ];
}

function endpointLabel(paths) {
  const names = paths.map(path => path.short).sort();
  return names.length > 4 ? `${names[0]} +${names.length - 1}` : names.join('/');
}

function tokensLabel(start, end) {
  return start + 1 === end ? `Token ${end}` : `Tokens ${start + 1}–${end}`;
}

// The guide marks the selected token column in either layout. Its marks are
// drawn before the data so it never covers a line or an event.
function positionGuide(chart, x, position, top, bottom) {
  if (!Number.isInteger(position)) return;
  chart.append(svg('path', {
    d: `M${x},${top}V${bottom}`,
    stroke: '#f5dfae', 'stroke-width': 1.2, 'stroke-opacity': 0.8,
    'stroke-dasharray': '2 3', 'pointer-events': 'none', 'data-position-guide': position,
  }));
  chart.append(svg('path', {
    d: `M${x-3.5},${top-3}h7l-3.5,5z`, fill: '#f5dfae', 'pointer-events': 'none',
  }));
}

// True coordinates anchor the rings and leaders. Only the labels are packed
// apart, including when distinct token coordinates differ by less than a pixel.
function positionCallouts({chart, points, position, x, width, top, bottom, selectedKey, shared, pick}) {
  if (!Number.isInteger(position) || !points.length) return;
  const groups = new Map();
  for (const point of points) {
    if (!groups.has(point.y)) groups.set(point.y, {y:point.y, members:[]});
    groups.get(point.y).members.push(point);
  }
  const rows = [...groups.values()].sort((a,b) => a.y - b.y);
  const chipHeight = 19, labelGap = 3;
  const chipWidth = path => Math.max(20, path.short.length * 7.5 + 10);
  const fullWidth = row => row.members.reduce((size, {path}) => size + chipWidth(path) + labelGap, -labelGap);
  const maxWidth = Math.max(...rows.map(fullWidth));
  const rightRoom = width - x - 18, leftRoom = x - 18;
  const labelRight = rightRoom >= maxWidth || (leftRoom < maxWidth && rightRoom >= leftRoom);
  const room = labelRight ? rightRoom : leftRoom;
  let freeTop = top;
  for (const row of rows) {
    let cursor = 0, line = 0;
    row.width = 0;
    for (const member of row.members) {
      const cw = chipWidth(member.path);
      if (cursor && cursor + cw > room) { line++; cursor = 0; }
      member.left = cursor;
      member.top = line * (chipHeight + labelGap);
      row.width = Math.max(row.width, cursor + cw);
      cursor += cw + labelGap;
    }
    row.height = (line + 1) * (chipHeight + labelGap) - labelGap;
    row.labelY = Math.max(freeTop, row.y - row.height / 2);
    freeTop = row.labelY + row.height + 4;
  }
  // Keep the final callout inside the plot, then work upwards if needed.
  let freeBottom = bottom;
  for (let i = rows.length - 1; i >= 0; i--) {
    const row = rows[i];
    row.labelY = Math.min(row.labelY, freeBottom - row.height);
    freeBottom = row.labelY - 4;
  }
  const overlay = svg('g', {'data-inspected-position':position});
  const endLabels = [...chart.querySelectorAll('[data-end-label]')];
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const labelX = Math.max(3, Math.min(width - row.width - 3, labelRight ? x + 15 : x - 15 - row.width));
    const joint = labelRight ? labelX : labelX + row.width;
    const centerY = row.labelY + row.height / 2;
    const nearest = Math.min(row.y - (rows[i-1]?.y ?? -Infinity), (rows[i+1]?.y ?? Infinity) - row.y);
    const radius = Math.max(2.1, Math.min(5.6, nearest / 2.6));
    const group = svg('g', {'data-anchor-x':x,'data-anchor-y':row.y,'data-label-y':row.labelY});
    group.append(svg('path', {d:`M${x},${row.y}L${joint},${centerY}`, stroke:'#d2e2df','stroke-opacity':.85, fill:'none','pointer-events':'none'}));
    group.append(svg('circle', {cx:x, cy:row.y, r:radius+1, fill:'#12313d','pointer-events':'none'}));
    // Separate arcs make every contributor visible at an exact coincidence.
    const segment = 100 / row.members.length;
    for (const [j,{path}] of row.members.entries()) {
      const attrs = {cx:x,cy:row.y,r:radius,fill:'none',stroke:path.color,'stroke-width':2.15,'pointer-events':'none','data-ring-path':path.key};
      if (row.members.length > 1) {
        Object.assign(attrs, {pathLength:100,'stroke-dasharray':`${segment * .94} ${100 - segment * .94}`,
          'stroke-dashoffset': -j * segment, transform:`rotate(-90 ${x} ${row.y})`});
      }
      group.append(svg('circle',attrs));
    }
    group.append(svg('circle',{cx:x,cy:row.y,r:1.45,fill:'#edf4e7','pointer-events':'none'}));
    for (const {path, token, left, top:dy} of row.members) {
      const selected = path.key === selectedKey;
      const cw = chipWidth(path);
      const chip = svg('g', {class:'traj-click-target','data-position-path':path.key,'data-token-id':token,'data-position':position});
      chip.append(svg('rect',{x:labelX+left,y:row.labelY+dy,width:cw,height:chipHeight,rx:4,fill:selected ? '#e9f2dd' : '#153440',stroke:path.color,'stroke-width':selected ? 2 : 1.25}));
      chip.append(svg('text',{x:labelX+left+cw/2,y:row.labelY+dy+chipHeight/2+4,'text-anchor':'middle',fill:selected ? '#183640' : path.color,'font-size':11.5,'font-weight':700,'font-family':'ui-monospace, monospace'},path.short));
      chip.append(svg('title',{},`${path.name} · ${shared ? 'shared history · ' : ''}position ${position} · token ID ${token}`));
      chip.addEventListener('click', event => {event.stopPropagation();pick(shared ? HISTORY : path.key, position);});
      group.append(chip);
    }
    // A callout already identifies any terminal glyph that it covers. Keep
    // nearby endpoint lettering from showing through a chip or leader label.
    for (const text of endLabels) {
      const length = text.textContent.length * 7.5;
      const endX = Number(text.getAttribute('x')) - (text.getAttribute('text-anchor') === 'end' ? length : 0);
      const endY = Number(text.getAttribute('y'));
      if (endX < labelX + row.width + 3 && endX + length > labelX - 3 && endY - 10 < row.labelY + row.height && endY + 2 > row.labelY) text.setAttribute('visibility','hidden');
    }
    overlay.append(group);
  }
  chart.append(overlay);
}

// PC1 is fitted once on every vocabulary item. Only annotation labels move to
// avoid collisions; points and their straight connectors use the measured score.
function drawEmbeddingPlot({
  plot,
  width,
  history,
  prompt,
  drawn,
  selectedKey,
  selectedPosition,
  geometry,
  pick,
  nameFor,
}) {
  const w = Math.max(260, Math.round(width || plot.clientWidth || 700));
  const h = Math.max(w < 520 ? 258 : 298, (drawn.length + 1) * 24 + 88);
  const left = 45,
    right = w - 34,
    top = 37,
    bottom = h - 49;
  const boundary = prompt.length;
  const maxPosition = boundary + Math.max(1, ...drawn.map((path) => path.ids.length));
  const { scores, min, max } = geometry;
  const x = (pos) => left + ((right - left) * pos) / maxPosition;
  const y = (score) => bottom - ((bottom - top) * (score - min)) / (max - min);
  const chart = svg('svg', {
    viewBox: `0 0 ${w} ${h}`,
    width: w,
    height: h,
    focusable: 'false',
    'data-layout': 'embedding',
  });
  const add = (tag, attributes, text) => {
    const node = svg(tag, attributes, text);
    chart.append(node);
    return node;
  };
  const textAt = (px, py, text, extra = {}) =>
    add('text', { x: px, y: py, class: 'traj-svg-label', ...extra }, text);

  textAt(left, 14, x(boundary) - left < 44 ? 'INPUT' : w < 440 ? 'HISTORY' : 'SHARED HISTORY');
  textAt(x(boundary) + 9, 14, w < 440 ? 'FUTURES' : 'POSSIBLE FUTURES');
  textAt(1, 14, 'PC1');
  // Use the fixed vocabulary-wide extrema plus readable interior ticks. Zero is
  // a centered coordinate in this projection and merits an explicit gridline.
  const approximate = (max - min) / 5;
  const magnitude = 10 ** Math.floor(Math.log10(approximate));
  const steps = [1, 2, 2.5, 5, 10].map((value) => magnitude * value);
  const step = steps.reduce((best, value) =>
    Math.abs(value - approximate) < Math.abs(best - approximate) ? value : best,
  );
  const yTicks = [min, max];
  for (let i = Math.ceil(min / step); i <= Math.floor(max / step); i++) {
    const tick = i * step;
    if (tick === 0 || (y(min) - y(tick) > 14 && y(tick) - y(max) > 14)) yTicks.push(tick);
  }
  for (const score of new Set(yTicks)) {
    const py = y(score);
    add('path', {
      d: `M${left} ${py}H${right}`,
      stroke: '#99b9b4',
      opacity: score === 0 ? 0.63 : 0.23,
      fill: 'none',
      'stroke-width': score === 0 ? 1.1 : 0.8,
    });
    textAt(left - 6, py + 4, Number(score.toFixed(3)).toString(), { 'text-anchor': 'end' });
  }
  add('path', { d: `M${x(boundary)} 22V${bottom + 5}`, class: 'traj-boundary' });
  positionGuide(chart, x(selectedPosition), selectedPosition, top, bottom);
  const ticks = new Set([1, boundary, maxPosition]);
  const tokenStep = w < 500 ? 16 : 8;
  for (let pos = boundary + tokenStep; pos < maxPosition; pos += tokenStep) {
    if (x(maxPosition) - x(pos) > 25) ticks.add(pos);
  }
  for (const pos of ticks) {
    add('path', { d: `M${x(pos)} ${bottom + 3}v4`, class: 'traj-tick' });
    textAt(x(pos), bottom + 21, String(pos), { 'text-anchor': 'middle' });
  }
  textAt((left + right) / 2, h - 5, 'Token position', { 'text-anchor': 'middle' });

  const points = new Map(),
    endpoints = new Map();
  function drawSeries(path, ids, offset) {
    if (!ids.length) return;
    const input = path.key === history.key;
    const active = path.key === selectedKey;
    let d = input ? '' : `M${x(boundary)},${y(scores[prompt[boundary - 1]])}`;
    for (let i = 0; i < ids.length; i++) {
      const token = ids[i],
        pos = offset + i + 1,
        score = scores[token];
      const px = x(pos),
        py = y(score);
      d += `${d ? 'L' : 'M'}${px},${py}`;
      // Group exact projected coordinates. Distinct token IDs can coincide too.
      const key = `${pos}:${score}`;
      if (!points.has(key)) points.set(key, { x: px, y: py, pos, members: [] });
      points.get(key).members.push({ path, token });
      if (!input && i === ids.length - 1) {
        if (!endpoints.has(key)) endpoints.set(key, { x: px, y: py, pos, members: [] });
        endpoints.get(key).members.push(path);
      }
    }
    const attrs = {
      d,
      fill: 'none',
      stroke: path.color,
      'stroke-width': active ? 2.9 : 1.65,
      'stroke-opacity': active || input ? 1 : 0.64,
      'stroke-linejoin': 'round',
      'data-line': path.key,
    };
    if (path.source === 'observed') attrs['stroke-dasharray'] = '5 4';
    add('path', attrs);
    add('path', {
      d,
      fill: 'none',
      stroke: 'transparent',
      'stroke-width': 7,
      'data-pick': path.key,
      class: 'traj-click-target',
    });
  }
  drawSeries(history, prompt, 0);
  const byEmphasis = [
    ...drawn.filter((path) => path.key !== selectedKey),
    ...drawn.filter((path) => path.key === selectedKey),
  ];
  for (const path of byEmphasis) drawSeries(path, path.visible, boundary);

  // Render the active point last so its ring stays legible where other tokens
  // have nearby scores. Keyboard users can inspect even an exactly covered token.
  const selectedPoints = [],
    ordinaryPoints = [];
  for (const point of points.values()) {
    (point.members.some((m) => m.path.key === selectedKey) ? selectedPoints : ordinaryPoints).push(point);
  }
  for (const point of [...ordinaryPoints, ...selectedPoints]) {
    const member = point.members.find((m) => m.path.key === selectedKey) || point.members[0];
    const isPath = member.path.key === selectedKey;
    const isSelected = isPath && point.pos === selectedPosition;
    const color = member.path.color;
    const attrs = { cx: point.x, cy: point.y, 'pointer-events': 'none' };
    if (isSelected)
      add('circle', { ...attrs, r: 7.1, fill: '#12313d', stroke: '#fff7cf', 'stroke-width': 1.6 });
    add('circle', {
      ...attrs,
      r: isSelected ? 3.8 : isPath ? 2.25 : 1.65,
      fill: color,
      'fill-opacity': isPath ? 1 : 0.83,
      'data-token-id': member.token,
      'data-position': point.pos,
    });
    const target = add('circle', {
      cx: point.x,
      cy: point.y,
      r: 5.4,
      fill: 'transparent',
      class: 'traj-click-target',
      'data-pick': member.path.key,
      'data-pos': point.pos,
    });
    const description = point.members
      .map((m) => `${m.path.short}: ${nameFor(m.token)} (ID ${m.token})`)
      .join(' · ');
    target.append(svg('title', {}, `Token ${point.pos} · ${description}`));
  }

  // Endpoint glyphs remain on the measured coordinate. Only their text is
  // displaced when necessary, with a leader back to the measured endpoint.
  const placed = [];
  for (const endpoint of [...endpoints.values()].sort((a, b) => a.y - b.y)) {
    const label = endpointLabel(endpoint.members);
    const labelWidth = label.length * 7.5;
    const lx = Math.max(left, Math.min(endpoint.x + 7, w - labelWidth - 3));
    const base = Math.max(top + 4, Math.min(bottom + 3, endpoint.y + 4));
    const displacements = [0];
    for (let i = 1; i <= endpoints.size + 1; i++) displacements.push(14 * i, -14 * i);
    const ly =
      displacements
        .map((dy) => base + dy)
        .find(
          (candidate) =>
            candidate >= top - 4 &&
            candidate <= bottom + 4 &&
            placed.every(
              (other) =>
                lx >= other.right + 3 ||
                lx + labelWidth <= other.left - 3 ||
                Math.abs(candidate - other.y) >= 13,
            ),
        ) ?? base;
    placed.push({ left: lx, right: lx + labelWidth, y: ly });
    const color = endpoint.members.length > 1 ? '#eff7ec' : endpoint.members[0].color;
    if (Math.abs(ly - base) > 5 || lx < endpoint.x)
      add('path', {
        d: `M${endpoint.x},${endpoint.y}L${lx + 1},${ly - 4}`,
        'stroke-width': 0.8,
        stroke: color,
        opacity: 0.8,
        fill: 'none',
        'pointer-events': 'none',
      });
    const target = endpoint.members.find((path) => path.key === selectedKey) || endpoint.members[0];
    textAt(lx, ly, label, {
      class: 'traj-path-letter traj-click-target', 'data-end-label':'',
      fill: color,
      'data-pick': target.key,
      'data-pos': endpoint.pos,
    });
  }
  const shared = Number.isInteger(selectedPosition) && selectedPosition <= boundary;
  const atPosition = [];
  for (const path of shared ? [history, ...drawn] : drawn) {
    const token = shared ? prompt[selectedPosition-1] : path.visible[selectedPosition-boundary-1];
    if (token !== undefined) atPosition.push({path,token,y:y(scores[token])});
  }
  positionCallouts({chart,points:atPosition,position:selectedPosition,x:x(selectedPosition),width:w,top,bottom,selectedKey,shared,pick});
  chart.addEventListener('click', (event) => {
    const hit = event.target.closest('[data-pick]');
    if (!hit) return;
    const key = hit.dataset.pick;
    const isHistory = key === history.key;
    const path = isHistory ? history : drawn.find((p) => p.key === key);
    if (!path) return;
    if (hit.dataset.pos) {
      pick(key, Number(hit.dataset.pos));
      return;
    }
    const rect = chart.getBoundingClientRect();
    if (rect.width === 0) return;
    const px = ((event.clientX - rect.left) * w) / rect.width;
    const nearest = Math.round(((px - left) * maxPosition) / (right - left));
    const start = isHistory ? 1 : boundary + 1,
      end = isHistory ? boundary : boundary + path.visible.length;
    pick(key, Math.max(start, Math.min(end, nearest)));
  });
  plot.replaceChildren(chart);
}

/** Mount a timeline for one synthetic patient's prompt, replays and live output. */
export function createTrajectoryMap(host, { onSelectPath, onVisibilityChange, geometry = null, lookup = null } = {}) {
  const id = `seek-map-${++instance}`;
  const panel = document.createElement('section');
  panel.className = 'traj-map';
  panel.setAttribute('aria-labelledby', `${id}-heading`);
  panel.innerHTML = `
    <div class="traj-map-head"><div><h2 id="${id}-heading">Trajectory map</h2><p>Each colored path is one possible future for the same patient. Follow a line from left to right and select a ring to read the event.</p></div></div>
    <div class="traj-paths-head"><h3 id="${id}-paths">Show paths</h3><span class="traj-path-count" role="status"></span></div>
    <div class="traj-legend" role="group" aria-labelledby="${id}-paths"></div>
    <div class="traj-plot" aria-hidden="true"></div><p class="traj-caption"></p>
    <div class="traj-inspector" role="group" aria-labelledby="${id}-group">
      <div class="traj-group-head">
        <div class="traj-readout" aria-live="polite" aria-atomic="true"><span class="traj-location"></span><h3 class="traj-event-name" id="${id}-group"></h3><span class="traj-event-detail"></span></div>
        <div class="traj-event-controls"><button type="button" data-dir="-1" aria-label="Previous event">‹</button><select aria-label="Choose an event on the selected path"></select><button type="button" data-dir="1" aria-label="Next event">›</button></div>
      </div>
    </div>
    <details class="traj-view-tools"><summary>Advanced map settings and token details</summary>
      <div class="traj-layout-label"><span id="${id}-layout">Map layout</span><span class="traj-view-meta" role="status"></span></div>
      <div class="traj-views" role="group" aria-labelledby="${id}-layout">
        <button type="button" data-view="branches" aria-labelledby="${id}-branches" aria-describedby="${id}-branches-help"><span id="${id}-branches">Branching paths</span><small id="${id}-branches-help">Trace where token sequences split.</small></button>
        <button type="button" data-view="embedding" aria-labelledby="${id}-pca" aria-describedby="${id}-pca-help"><span id="${id}-pca">Embedding height (PCA)</span><small id="${id}-pca-help">Project each token’s learned vector onto one axis.</small></button>
      </div>
      <div class="traj-token-panel" role="group" aria-labelledby="${id}-position">
        <div class="traj-token-head"><h4 id="${id}-position">Raw token position</h4>
          <div class="traj-event-controls traj-token-controls"><button type="button" data-token-dir="-1" aria-label="Previous token position">‹</button><select class="traj-token-select" aria-labelledby="${id}-position"></select><button type="button" data-token-dir="1" aria-label="Next token position">›</button></div></div>
        <p class="traj-group-help">An event can use several tokens. For example, the name of a lab test and its result can occupy two positions in the sequence.</p>
        <p class="traj-token-context"></p>
        <div class="traj-token-details" aria-live="polite" aria-atomic="true"><strong class="traj-token-name"></strong><code class="traj-token-raw"></code><a class="traj-token-link">Dictionary entry</a></div>
      </div>
      <div class="traj-comparison">
        <table class="traj-cosines"><caption>Paths at the selected position</caption><thead><tr><th scope="col">Path</th><th scope="col">Token</th><th scope="col" class="traj-cosine-heading">Cosine</th></tr></thead><tbody></tbody></table>
        <p class="traj-metric-note"></p><p class="traj-projection-note"></p>
      </div>
    </details>
    <div class="traj-sequences" role="group" aria-labelledby="${id}-sequences">
      <h3 id="${id}-sequences">Events along each path</h3>
      <p>Read down each list in time order. New visits appear in bold. Events at the same place in two lists can occur on different days.</p>
      <div class="traj-sequence-grid"></div>
    </div>`;
  host.replaceChildren(panel);
  const find = (selector) => panel.querySelector(selector);
  const plot = find('.traj-plot');
  const legend = find('.traj-legend');
  let hiddenKeys = new Set(['observed']);
  const eventSelect = find('.traj-event-controls select');
  const tokenSelect = find('.traj-token-select');
  const embedButton = find('[data-view=embedding]');
  const branchButton = find('[data-view=branches]');
  const page = host.ownerDocument.defaultView;
  const params = new URLSearchParams(page.location.search);
  let preferredView = 'branches';
  // A shared example opens in its intended layout without changing the saved preference.
  if (params.get('layout') === 'pca' || params.get('compare') === 'rejoin') {
    preferredView = 'embedding';
  } else if (params.get('layout') !== 'branches') {
    try {
      if (page.localStorage.getItem(LAYOUT_KEY) === 'embedding') preferredView = 'embedding';
    } catch { /* Storage is optional, including in embedded previews. */ }
  }
  find('.traj-view-tools').open = preferredView === 'embedding';
  let geometryState = geometry ? 'ready' : 'loading';
  let selectedPosition = null;
  let lastTokenMenu = '';
  let lastComparison = '';
  const previous = find('[data-dir="-1"]');
  const next = find('[data-dir="1"]');
  let current,
    all = [],
    drawn = [],
    active,
    selectedKey,
    selectedIndex = 0,
    width = 0;
  let decoded = new Map();

  function changeVisibility(key, show) {
    if (show) hiddenKeys.delete(key); else hiddenKeys.add(key);
    if (onVisibilityChange) onVisibilityChange(key, show); else draw();
  }

  function selectPath(key, index) {
    if (hiddenKeys.has(key)) changeVisibility(key, true);
    const oldPosition = selectedPosition;
    selectedKey = key;
    selectedIndex = index ?? 0;
    selectedPosition = Number.isInteger(index) ? decoded.get(key)?.[index]?.end : oldPosition;
    draw();
    if (key !== HISTORY) onSelectPath?.(key);
  }

  function selectEvent(index, position) {
    if (!Number.isInteger(index) || index < 0 || index >= (decoded.get(selectedKey)?.length || 0)) return;
    selectedIndex = index;
    const offset = selectedKey === HISTORY ? 0 : current.prompt.length;
    selectedPosition = position ?? Math.max(offset + 1, decoded.get(selectedKey)[index].start + 1);
    draw();
  }

  // Positions count the full prompt and continuation starting at one. Preserve
  // the decoded event when inspecting individual code factors or result bins.
  function syncPosition() {
    const history = active.key === HISTORY;
    const offset = history ? 0 : current.prompt.length;
    const count = history ? current.prompt.length : active.visible.length;
    if (!count) {
      selectedPosition = null;
      selectedIndex = 0;
      return;
    }
    const events = decoded.get(selectedKey) || [];
    const initial = (events[selectedIndex]?.start ?? offset) + 1;
    selectedPosition = Math.max(offset + 1, Math.min(offset + count, selectedPosition ?? initial));
    selectedIndex = Math.max(
      0,
      events.findIndex((event) => event.start < selectedPosition && selectedPosition <= event.end),
    );
  }

  function inspectToken(pathKey, position) {
    if (!current || !Number.isInteger(position)) return false;
    const inHistory = position >= 1 && position <= current.prompt.length;
    const path = all.find((p) => p.key === pathKey);
    if (pathKey !== HISTORY && !path) return false;
    if (
      !inHistory &&
      (!path || position <= current.prompt.length || position > current.prompt.length + path.visible.length)
    )
      return false;
    if (hiddenKeys.has(pathKey)) changeVisibility(pathKey, true);
    selectedKey = inHistory ? HISTORY : pathKey;
    selectedPosition = position;
    draw();
    return true;
  }

  function chooseToken(pathKey, position) {
    const changed = pathKey !== selectedKey;
    if (inspectToken(pathKey, position) && changed && pathKey !== HISTORY) onSelectPath?.(pathKey);
  }

  function makeChip(path) {
    const chip = document.createElement('span');
    chip.className = 'traj-chip';
    chip.textContent = path.short;
    return chip;
  }

  function drawLegend(history) {
    const entries = [history, ...all];
    const keys = entries.map(path => `${path.key}/${path.short}/${path.name}/${path.seed}`).join('|');
    if (legend.dataset.keys !== keys) {
      // Recreate only when a run is added or renamed, preserving keyboard focus.
      const focused = legend.contains(document.activeElement) ? document.activeElement.dataset : null;
      const controls = entries.map(path => {
        const control = document.createElement('span');
        control.className = 'traj-path-control';
        control.style.setProperty('--traj-color', path.color);
        if (path.key !== HISTORY) {
          const toggle = document.createElement('input');
          toggle.type = 'checkbox';
          toggle.dataset.visibleKey = path.key;
          toggle.setAttribute('aria-label', `Show ${path.name} on the map`);
          toggle.addEventListener('change', () => changeVisibility(path.key, toggle.checked));
          control.append(toggle);
        }
        const button = document.createElement('button');
        button.type = 'button';
        button.dataset.key = path.key;
        button.setAttribute('aria-label', `Inspect ${path.name}`);
        button.append(makeChip(path), document.createTextNode(path.name));
        if (Number.isInteger(path.seed)) {
          const seed = document.createElement('small'); seed.textContent = `seed ${path.seed}`; button.append(seed);
        }
        button.addEventListener('click', () => selectPath(path.key));
        control.append(button);
        return control;
      });
      legend.replaceChildren(...controls);
      legend.dataset.keys = keys;
      if (focused) Array.from(legend.querySelectorAll('input,button')).find(el =>
        focused.key ? el.dataset.key === focused.key : el.dataset.visibleKey === focused.visibleKey)?.focus({preventScroll:true});
    }
    for (const button of legend.querySelectorAll('button')) button.setAttribute('aria-pressed', String(button.dataset.key === selectedKey));
    for (const toggle of legend.querySelectorAll('input')) {
      toggle.checked = !hiddenKeys.has(toggle.dataset.visibleKey);
      toggle.parentElement.classList.toggle('is-hidden-path', !toggle.checked);
    }
    setReadout('.traj-path-count', `${drawn.length} of ${all.length} continuations shown`);
  }

  function setReadout(selector, value) {
    const field = find(selector);
    if (field.textContent !== value) field.textContent = value;
  }

  let eventMenuLabels = [];
  function drawInspector() {
    const events = decoded.get(selectedKey) || [];
    selectedIndex = Math.max(0, Math.min(selectedIndex, events.length - 1));
    const event = events[selectedIndex];
    setReadout(
      '.traj-location',
      event ? `${active.name} · Event ${selectedIndex + 1} of ${events.length} · ${tokensLabel(event.start, event.end)}${selectedKey !== HISTORY && event.start < current.prompt.length ? ' (begins in history)' : ''}` : active.name,
    );
    setReadout('.traj-event-name', event?.label || 'Waiting for the next token');
    const range = event?.measurementRanges?.map((bin) => bin.label).join(' or ');
    const note = event?.measurementRanges?.length !== 1 ? event?.measurementNote : '';
    setReadout(
      '.traj-event-detail',
      [event?.detail, range && `Fitted range ${range}`, note].filter(Boolean).join(' · '),
    );
    const labels = events.length ? events.map((item, i) => `${i + 1}. ${item.label}`) : ['No events yet'];
    if (
      labels.length !== eventMenuLabels.length ||
      labels.some((label, i) => label !== eventMenuLabels[i])
    ) {
      eventSelect.replaceChildren(...labels.map((label, i) => new Option(label, String(i))));
      eventMenuLabels = labels;
    }
    eventSelect.selectedIndex = selectedIndex;
    eventSelect.disabled = !events.length;
    previous.disabled = selectedIndex <= 0;
    next.disabled = selectedIndex >= events.length - 1;
  }

  function entry(id) {
    return lookup?.byId(id) || describeToken(id, current.vocabulary);
  }

  function drawViewControls(embedding) {
    embedButton.disabled = geometryState === 'unavailable';
    embedButton.setAttribute('aria-pressed', String(embedding));
    branchButton.setAttribute('aria-pressed', String(!embedding));
    setReadout(
      '.traj-view-meta',
      geometryState === 'unavailable'
        ? 'PCA coordinates could not be loaded.'
        : !geometry && preferredView === 'embedding' ? 'Loading PCA coordinates. Showing branching paths for now.' : '',
    );
    setReadout(
      '.traj-caption',
      embedding
        ? 'Each point shows a token’s sequence position and its first principal component (PC1) score. Lettered markers identify the paths at the selected position. Paths that meet at the same height share a marker.'
        : 'Paths stay together while their tokens match. Rings mark events, and the horizontal axis counts tokens. The letters identify each path.',
    );
  }

  let lastSequences = '';
  function drawSequences() {
    const grid = find('.traj-sequence-grid');
    const signature = [current.caseId, ...drawn.map(path => path.key + '/' + path.visible.join(','))].join('|');
    if (signature !== lastSequences) {
      lastSequences = signature;
      const lanes = drawn.map(path => {
        const lane = document.createElement('div');
        lane.className = 'traj-sequence';
        lane.style.setProperty('--traj-color', path.color);
        const title = document.createElement('h4');
        title.append(makeChip(path), document.createTextNode(path.name));
        const list = document.createElement('ol');
        list.dataset.path = path.key;
        list.tabIndex = 0;
        list.setAttribute('aria-label', `Events in ${path.name}`);
        for (const event of decoded.get(path.key)) {
          const row = document.createElement('li');
          row.dataset.kind = event.category;
          row.textContent = event.label;
          list.append(row);
        }
        lane.append(title, list);
        if (!list.childElementCount) {
          const empty = document.createElement('p');
          empty.textContent = 'Waiting for the first token.';
          lane.append(empty);
        }
        return lane;
      });
      if (lanes.length) grid.replaceChildren(...lanes);
      else grid.textContent = 'Choose a path above to read its events.';
    }
    for (const list of grid.querySelectorAll('ol')) {
      list.querySelector('[aria-current]')?.removeAttribute('aria-current');
      if (list.dataset.path === selectedKey) list.children[selectedIndex]?.setAttribute('aria-current', 'step');
    }
  }

  function tokenAt(path, position) {
    if (position == null) return undefined;
    if (position <= current.prompt.length) return current.prompt[position - 1];
    return path.visible?.[position - current.prompt.length - 1];
  }

  function comparisonRows(id, paths) {
    const body = find('.traj-cosines tbody');
    const comparisons = paths.map((path) => ({ path, other: tokenAt(path, selectedPosition) }));
    const signature = [
      geometry?.vectorState,
      selectedKey,
      selectedPosition,
      id,
      ...comparisons.map((c) => `${c.path.key}|${c.path.short}|${c.path.name}|${c.other}`),
    ].join('/');
    if (signature === lastComparison) return;
    lastComparison = signature;
    const rows = comparisons.map(({ path, other }) => {
      const row = document.createElement('tr');
      row.dataset.path = path.key;
      row.style.setProperty('--traj-color', path.color);
      const isReference = path.key === selectedKey;
      if (isReference) row.className = 'traj-reference-row';
      const pathName = document.createElement('th');
      pathName.scope = 'row';
      const canInspect = selectedPosition > current.prompt.length && other !== undefined;
      const label = document.createElement(canInspect ? 'button' : 'span');
      label.className = 'traj-path-label';
      if (canInspect) {
        label.type = 'button';
        label.dataset.inspect = path.key;
        label.setAttribute('aria-label', `Inspect ${path.name} at position ${selectedPosition}`);
        label.setAttribute('aria-pressed', String(isReference));
      }
      label.append(makeChip(path), document.createTextNode(path.name));
      pathName.append(label);
      const token = document.createElement('td');
      const sim = document.createElement('td');
      if (other === undefined || id === undefined) {
        token.textContent = 'No token at this position';
        sim.textContent = 'N/A';
      } else {
        const item = entry(other);
        const title = document.createElement('span');
        title.textContent = `${item.label} · ID ${other}`;
        title.title = item.token;
        const relation = document.createElement('small');
        const isClose =
          geometry &&
          Math.abs(geometry.scores[id] - geometry.scores[other]) <= 0.01 * (geometry.max - geometry.min);
        relation.textContent =
          isReference ? 'Selected reference token' : id === other
            ? 'Identical token'
            : geometry && geometry.scores[id] === geometry.scores[other]
              ? 'Different tokens at the same PC1 height'
              : isClose
                ? 'Different tokens within 1% of the PC1 range'
                : 'Different token';
        token.append(title, relation);
        const cosine = geometry?.cosine(id, other);
        sim.textContent = Number.isFinite(cosine)
          ? cosine.toFixed(4)
          : geometry?.vectorState === 'loading'
            ? 'Loading…'
            : 'Unavailable';
        if (Number.isFinite(cosine)) sim.title = String(cosine);
      }
      row.append(pathName, token, sim);
      return row;
    });
    body.replaceChildren(...rows);
    setReadout('.traj-cosines caption', selectedPosition == null ? 'Paths at the selected position' : `Compare paths at position ${selectedPosition}`);
    setReadout('.traj-cosine-heading', `Cosine to ${active.short}`);
    setReadout(
      '.traj-metric-note',
      geometry
        ? `Different tokens can overlap in the PC1 view. Cosine compares the two token embeddings in all ${geometry.dimensions} dimensions at this position, from −1 (opposite directions) to 1 (same direction). Comparing whole trajectories requires a sequence-level measure.`
        : 'Cosine values require the embedding vectors. Token identities and positions remain available.',
    );
    setReadout('.traj-projection-note', geometry ? `PCA detail · The first principal component explains ${(100 * geometry.variance).toFixed(2)}% of the variance across ${geometry.scores.length.toLocaleString('en-US')} normalized token embeddings.` : '');
  }

  function drawTokenInspector() {
    const isHistory = active.key === HISTORY;
    const visible = isHistory ? current.prompt : active.visible;
    const offset = isHistory ? 0 : current.prompt.length;
    const events = decoded.get(selectedKey) || [];
    const signature = `${current.caseId}/${selectedKey}/${offset}/${visible.join(',')}`;
    if (lastTokenMenu !== signature) {
      tokenSelect.replaceChildren(
        ...events.map((event, i) => {
          const group = document.createElement('optgroup');
          group.label = `Event ${i + 1} · ${event.label}`;
          for (let pos = Math.max(offset, event.start); pos < event.end; pos++) {
            const label = entry(visible[pos - offset]).label;
            group.append(new Option(`Position ${pos + 1} · ${label}`, String(pos + 1)));
          }
          return group;
        }),
      );
      if (!visible.length) tokenSelect.add(new Option('No tokens yet', ''));
      lastTokenMenu = signature;
    }
    tokenSelect.value = selectedPosition == null ? '' : String(selectedPosition);
    tokenSelect.disabled = !visible.length;
    find('[data-token-dir="-1"]').disabled = !visible.length || selectedPosition <= offset + 1;
    find('[data-token-dir="1"]').disabled = !visible.length || selectedPosition >= offset + visible.length;
    const id = tokenAt(active, selectedPosition);
    const selected = id === undefined ? null : entry(id);
    const event = events[selectedIndex];
    setReadout('.traj-token-context', selected && event
      ? `Token ${selectedPosition - event.start} of ${event.end - event.start} in event ${selectedIndex + 1} · Sequence position ${selectedPosition}`
      : '');
    setReadout('.traj-token-name', selected ? selected.label : 'Waiting for the first token');
    setReadout(
      '.traj-token-raw',
      selected
        ? `ID ${id} · ${selected.token}${geometry ? ` · PC1 ${geometry.scores[id].toFixed(4)}` : ''}`
        : '',
    );
    const link = find('.traj-token-link');
    link.hidden = !selected || !lookup;
    if (selected) link.href = `#token-${id}`;
    find('.traj-cosines').hidden = !selected;
    comparisonRows(id, isHistory ? [active, ...drawn] : drawn);
  }

  function drawPlot(history) {
    const w = Math.max(260, Math.round(width || plot.clientWidth || 700));
    const rowHeight = w < 500 ? 40 : 54;
    const h = 109 + Math.max(2, drawn.length - 1) * rowHeight;
    const center = (h - 4) / 2;
    const left = 45,
      right = w - 34,
      nPrompt = current.prompt.length;
    const maxPos = nPrompt + Math.max(1, ...drawn.map((p) => p.ids.length));
    const x = (position) => left + ((right - left) * position) / maxPos;
    const boundary = x(nPrompt);
    const chart = svg('svg', { viewBox: `0 0 ${w} ${h}`, width: w, height: h, focusable: 'false', 'data-layout': 'branches' });
    const label = (tx, ty, value, attrs = {}) =>
      chart.append(svg('text', { x: tx, y: ty, class: 'traj-svg-label', ...attrs }, value));
    label(left, 14, boundary - left < 44 ? 'INPUT' : w < 440 ? 'HISTORY' : 'SHARED HISTORY');
    label(boundary + 9, 14, w < 440 ? 'FUTURES' : 'POSSIBLE FUTURES');
    chart.append(svg('path', { d: `M${boundary} 23V${h - 30}`, class: 'traj-boundary' }));
    positionGuide(chart, x(selectedPosition), selectedPosition, 25, h - 29);
    chart.append(
      svg('path', { d: `M${x(1)} ${center}H${boundary}`, stroke: history.color, 'stroke-width': 2.6 }),
    );

    // Axis numbers refer to positions in the entire prompt + continuation.
    const ticks = [1, nPrompt, maxPos];
    const tickStep = w < 500 ? 16 : 8;
    for (let t = nPrompt + tickStep; t < maxPos; t += tickStep) if (x(maxPos) - x(t) > 26) ticks.push(t);
    for (const t of ticks) {
      chart.append(svg('path', { d: `M${x(t)} ${h - 25}v4`, class: 'traj-tick' }));
      label(x(t), h - 6, String(t), { 'text-anchor': 'middle' });
    }

    const routes = layout(drawn, center, rowHeight);
    const clickable = (element, action, title) => {
      element.setAttribute('class', 'traj-click-target');
      element.append(svg('title', {}, title));
      element.addEventListener('click', action);
      chart.append(element);
    };
    function markers(path, events, coord) {
      let previousX = -Infinity;
      events.forEach((event, i) => {
        const [px, py] = coord(event.end);
        const selected = path.key === selectedKey && i === selectedIndex;
        // In dense timelines every event remains reachable via the inspector.
        if (!selected && i < events.length - 1 && px - previousX < (w < 500 ? 16 : 19)) return;
        previousX = px;
        if (selected)
          chart.append(
            svg('circle', {
              cx: px,
              cy: py,
              r: 8,
              fill: path.color,
              'fill-opacity': 0.2,
              stroke: path.color,
              'stroke-width': 1,
            }),
          );
        chart.append(
          svg('circle', {
            cx: px,
            cy: py,
            r: selected ? 4.2 : 3.1,
            fill: selected ? path.color : '#12313d',
            stroke: path.color,
            'stroke-width': 1.6,
          }),
        );
        clickable(
          svg('circle', { cx: px, cy: py, r: 7, fill: 'transparent' }),
          () => {
            if (path.key === selectedKey) selectEvent(i, event.end);
            else selectPath(path.key, i);
          },
          `${path.name} · ${event.label} · ${tokensLabel(event.start, event.end)}`,
        );
      });
    }

    const order = [
      ...drawn.filter((p) => p.key !== selectedKey),
      ...drawn.filter((p) => p.key === selectedKey),
    ];
    const endpoints = new Map();
    for (const path of order) {
      const nodes = routes.get(path.key);
      const count = path.visible.length;
      if (!count) continue;
      let d = `M${boundary} ${center}`;
      for (let i = 1; i <= count; i++) {
        const x0 = x(nPrompt + i - 1),
          x1 = x(nPrompt + i),
          third = (x1 - x0) / 3;
        const prev = nodes[i - 1],
          next = nodes[i];
        d += `C${x0 + third} ${prev.y + prev.slope / 3} ${x1 - third} ${next.y - next.slope / 3} ${x1} ${next.y}`;
      }
      const stroke = {
        d,
        fill: 'none',
        stroke: path.color,
        'stroke-width': path.key === selectedKey ? 3.2 : 2.25,
        'stroke-linecap': 'round',
      };
      if (path.source === 'observed') {
        stroke['stroke-dasharray'] = '5 5';
      } else {
        for (const offset of [-3.5, 3.5]) {
          chart.append(
            svg('path', {
              ...stroke,
              transform: `translate(0 ${offset})`,
              'stroke-width': 0.8,
              opacity: 0.32,
              'pointer-events': 'none',
            }),
          );
        }
      }
      chart.append(svg('path', { ...stroke, 'data-line':path.key }));
      clickable(
        svg('path', { d, fill: 'none', stroke: 'transparent', 'stroke-width': 10 }),
        () => selectPath(path.key),
        path.name,
      );
      const node = nodes[count];
      if (!endpoints.has(node)) endpoints.set(node, { x: x(nPrompt + count), y: node.y, paths: [] });
      endpoints.get(node).paths.push(path);
    }
    chart.append(
      svg('circle', {
        cx: boundary,
        cy: center,
        r: 7.4,
        fill: '#12313d',
        stroke: history.color,
        'stroke-width': 1,
        'pointer-events': 'none',
      }),
    );
    markers(history, decoded.get(HISTORY), (end) => [x(end), center]);
    for (const path of order) {
      const nodes = routes.get(path.key);
      markers(path, decoded.get(path.key), (end) => [x(end), nodes[end - nPrompt].y]);
    }
    for (const endpoint of endpoints.values()) {
      const letters = endpointLabel(endpoint.paths);
      const fill = endpoint.paths.length === 1 ? endpoint.paths[0].color : '#f2f7ed';
      const labelWidth = letters.length * 7.5;
      // Move a long combined label above the endpoint if necessary.
      const above = endpoint.x + labelWidth + 8 > w;
      label(above ? w - 2 : endpoint.x + 6, endpoint.y + (above ? -10 : 4), letters, {
        class: 'traj-path-letter', 'data-end-label':'',
        fill,
        'text-anchor': above ? 'end' : 'start',
      });
    }
    const shared = Number.isInteger(selectedPosition) && selectedPosition <= nPrompt;
    const atPosition = [];
    for (const path of shared ? [history, ...drawn] : drawn) {
      const offset = selectedPosition - nPrompt;
      const token = shared ? current.prompt[selectedPosition-1] : path.visible[offset-1];
      if (token !== undefined) atPosition.push({path,token,y:shared ? center : routes.get(path.key)[offset].y});
    }
    positionCallouts({chart,points:atPosition,position:selectedPosition,x:x(selectedPosition),width:w,top:25,bottom:h-29,selectedKey,shared,pick:chooseToken});
    plot.replaceChildren(chart);
  }

  function draw() {
    if (!current) return;
    const history = { key: HISTORY, short: 'H', name: 'Patient history', color: '#dce9d9' };
    drawn = all.filter(path => !hiddenKeys.has(path.key));
    active = [history, ...drawn].find((path) => path.key === selectedKey) || drawn[0] || history;
    selectedKey = active.key;
    syncPosition();
    drawLegend(history);
    drawInspector();
    drawSequences();
    const embedding = preferredView === 'embedding' && Boolean(geometry);
    drawViewControls(embedding);
    drawTokenInspector();
    if (embedding) {
      drawEmbeddingPlot({
        plot,
        width,
        history,
        prompt: current.prompt,
        drawn,
        selectedKey,
        selectedPosition,
        geometry,
        pick: chooseToken,
        nameFor: (id) => entry(id).label,
      });
    } else drawPlot(history);
  }

  function update(state) {
    const oldPath = all.find((path) => path.key === selectedKey);
    const atTail =
      !oldPath?.visible.length || selectedPosition === current?.prompt.length + oldPath.visible.length;
    const changedCase = current?.caseId !== state.caseId;
    const changedPath = current?.activeKey !== state.activeKey;
    if (changedCase || (changedPath && selectedKey !== state.activeKey)) {
      selectedKey = state.activeKey;
      selectedIndex = 0;
      selectedPosition = null;
    }
    if (state.hiddenKeys) hiddenKeys = new Set(state.hiddenKeys);
    else if (changedCase) hiddenKeys = new Set(['observed']);
    current = state;
    all = chartPaths(state.paths);
    const decode = lookup?.decode ?? ((ids) => decodeEvents(ids, state.vocabulary));
    decoded = new Map([[HISTORY, decode(state.prompt)]]);
    for (const path of all) {
      path.visible =
        path.key === state.activeKey &&
        !state.compareKeys?.includes(path.key) &&
        Number.isInteger(state.revealed)
          ? path.ids.slice(0, state.revealed)
          : path.ids;
      decoded.set(
        path.key,
        decode([...state.prompt, ...path.visible]).filter((event) => event.end > state.prompt.length),
      );
    }
    const selectedEvents = decoded.get(selectedKey) || [];
    if (changedCase) {
      // Start with a named event when the trajectory contains one.
      selectedIndex = Math.max(
        0,
        selectedEvents.findIndex((event) => event.detail),
      );
    } else if (state.followTail && atTail && selectedKey === state.activeKey) {
      selectedIndex = Math.max(0, selectedEvents.length - 1);
      selectedPosition = selectedEvents[selectedIndex]?.end ?? null;
    }
    draw();
  }

  function chooseLayout(layout) {
    preferredView = layout;
    try { page.localStorage.setItem(LAYOUT_KEY, layout); } catch { /* Use this visit's choice. */ }
    draw();
  }
  embedButton.addEventListener('click', () => chooseLayout('embedding'));
  branchButton.addEventListener('click', () => chooseLayout('branches'));
  find('.traj-cosines tbody').addEventListener('click', event => {
    const button = event.target.closest('button[data-inspect]');
    if (!button) return;
    const key = button.dataset.inspect;
    chooseToken(key, selectedPosition);
    // Changing the reference redraws the rows. Keep focus on that path.
    const buttons = panel.querySelectorAll('.traj-cosines button[data-inspect]');
    Array.from(buttons).find(item => item.dataset.inspect === key)?.focus({preventScroll: true});
  });
  tokenSelect.addEventListener('change', () => inspectToken(selectedKey, Number(tokenSelect.value)));
  for (const button of panel.querySelectorAll('[data-token-dir]')) {
    button.addEventListener('click', () =>
      inspectToken(selectedKey, selectedPosition + Number(button.dataset.tokenDir)),
    );
  }
  eventSelect.addEventListener('change', () => selectEvent(Number(eventSelect.value)));
  previous.addEventListener('click', () => selectEvent(selectedIndex - 1));
  next.addEventListener('click', () => selectEvent(selectedIndex + 1));
  const observer = new ResizeObserver((entries) => {
    const measured = Math.round(entries[0].contentRect.width);
    if (measured > 0 && measured !== width) {
      width = measured;
      draw();
    }
  });
  observer.observe(plot);
  return {
    update,
    inspectToken,
    setGeometry(value) {
      geometry = value;
      geometryState = value ? 'ready' : 'unavailable';
      lastComparison = '';
      draw();
    },
    setLookup(value) {
      lookup = value;
      lastSequences = '';
      lastTokenMenu = '';
      lastComparison = '';
      if (current) update({ ...current, followTail: false });
    },
    destroy() {
      observer.disconnect();
      panel.remove();
    },
  };
}
