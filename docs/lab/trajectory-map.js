import { decodeEvents } from './decode.js';

const SVG = 'http://www.w3.org/2000/svg';
const HISTORY = 'history';
const COLORS = ['#9ce7bd', '#88c8fc', '#ffac96'];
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

function chartPaths(paths, activeKey, compareKeys = []) {
  const recorded = paths.filter((path) => path.source === 'recorded');
  const live = paths.filter((path) => path.source === 'browser');
  // Show the active and compared browser runs; use the latest otherwise.
  const relevantKeys = new Set([activeKey, ...compareKeys]);
  const browser = live.filter((path) => relevantKeys.has(path.key));
  if (!browser.length && live.length) browser.push(live.at(-1));
  const observed = paths.find((path) => path.source === 'observed');
  return [
    ...recorded.map((path, i) => ({
      ...path,
      short: String.fromCharCode(65 + i),
      color: COLORS[i % COLORS.length],
    })),
    ...browser.map((path, index) => ({
      ...path,
      short: browser.length > 1 ? `L${index + 1}` : 'L',
      color: '#e4b4ff',
    })),
    ...(observed ? [{ ...observed, short: 'O', color: '#f1d390' }] : []),
  ];
}

function tokensLabel(start, end) {
  return start + 1 === end ? `Token ${end}` : `Tokens ${start + 1}–${end}`;
}

/** Mount a timeline for one synthetic patient's prompt, replays and live output. */
export function createTrajectoryMap(host, { onSelectPath } = {}) {
  const id = `seek-map-${++instance}`;
  const panel = document.createElement('section');
  panel.className = 'traj-map';
  panel.setAttribute('aria-labelledby', `${id}-heading`);
  panel.innerHTML = `
    <div class="traj-map-head"><div><h2 id="${id}-heading">Trajectory map</h2><p>Follow the shared history, then select a path or an event to inspect it.</p></div>
      <label class="traj-observed"><input type="checkbox"> Show observed continuation</label></div>
    <div class="traj-plot" aria-hidden="true"></div>
    <div class="traj-legend" role="group" aria-label="Select a path to inspect"></div>
    <div class="traj-inspector"><div class="traj-readout" aria-live="polite" aria-atomic="true"><span class="traj-location"></span><strong class="traj-event-name"></strong><span class="traj-event-detail"></span></div>
      <div class="traj-event-controls"><button type="button" data-dir="-1" aria-label="Previous event">‹</button><label><span class="traj-sr">Event to inspect</span><select></select></label><button type="button" data-dir="1" aria-label="Next event">›</button></div></div>
    <p class="traj-caption">Horizontal position counts tokens. Rings mark decoded events. Vertical spacing separates paths.</p>`;
  host.replaceChildren(panel);
  const find = (selector) => panel.querySelector(selector);
  const plot = find('.traj-plot');
  const legend = find('.traj-legend');
  const observedBox = find('input');
  const eventSelect = find('select');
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

  function selectPath(key, index = 0) {
    selectedKey = key;
    selectedIndex = index;
    draw();
    if (key !== HISTORY) onSelectPath?.(key);
  }

  function selectEvent(index) {
    if (!Number.isInteger(index) || index < 0 || index >= (decoded.get(selectedKey)?.length || 0))
      return;
    selectedIndex = index;
    draw();
  }

  function drawLegend(history) {
    const entries = [history, ...drawn];
    // Preserve keyboard focus when the displayed sequence/playhead updates.
    const keys = entries.map((path) => `${path.key}/${path.short}/${path.name}`).join('|');
    if (legend.dataset.keys !== keys) {
      legend.replaceChildren();
      for (const path of entries) {
        const button = document.createElement('button');
        button.type = 'button';
        button.dataset.key = path.key;
        button.style.setProperty('--traj-color', path.color);
        const chip = document.createElement('span');
        chip.className = 'traj-chip';
        chip.textContent = path.short;
        button.append(chip, document.createTextNode(path.name));
        button.addEventListener('click', () => selectPath(path.key));
        legend.append(button);
      }
      legend.dataset.keys = keys;
    }
    for (const button of legend.children)
      button.setAttribute('aria-pressed', String(button.dataset.key === selectedKey));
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
      `${active.name}${event ? ` · ${tokensLabel(event.start, event.end)}` : ''}`,
    );
    setReadout('.traj-event-name', event?.label || 'Waiting for the next token');
    setReadout('.traj-event-detail', event?.detail || '');
    const labels = events.length
      ? events.map((item, i) => `${i + 1}. ${item.label}`)
      : ['No events yet'];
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

  function drawPlot(history) {
    const w = Math.max(260, Math.round(width || plot.clientWidth || 700));
    const rowHeight = w < 500 ? 40 : 54;
    const h = 109 + Math.max(2, drawn.length - 1) * rowHeight;
    const center = (h - 4) / 2;
    const left = 9,
      right = w - 26,
      nPrompt = current.prompt.length;
    const maxPos = nPrompt + Math.max(1, ...drawn.map((p) => p.ids.length));
    const x = (position) => left + ((right - left) * position) / maxPos;
    const boundary = x(nPrompt);
    const chart = svg('svg', { viewBox: `0 0 ${w} ${h}`, width: w, height: h, focusable: 'false' });
    const label = (tx, ty, value, attrs = {}) =>
      chart.append(svg('text', { x: tx, y: ty, class: 'traj-svg-label', ...attrs }, value));
    label(left, 14, w < 440 ? 'HISTORY' : 'SHARED HISTORY');
    label(boundary + 9, 14, 'POSSIBLE FUTURES');
    chart.append(svg('path', { d: `M${boundary} 23V${h - 30}`, class: 'traj-boundary' }));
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
            if (path.key === selectedKey) selectEvent(i);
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
      chart.append(svg('path', stroke));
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
      const letters = endpoint.paths
        .map((p) => p.short)
        .sort()
        .join('/');
      const fill = endpoint.paths.length === 1 ? endpoint.paths[0].color : '#f2f7ed';
      const labelWidth = letters.length * 7.5;
      // Move a long combined label above the endpoint if necessary.
      const above = endpoint.x + labelWidth + 8 > w;
      label(above ? w - 2 : endpoint.x + 6, endpoint.y + (above ? -10 : 4), letters, {
        class: 'traj-path-letter',
        fill,
        'text-anchor': above ? 'end' : 'start',
      });
    }
    plot.replaceChildren(chart);
  }

  function draw() {
    if (!current) return;
    const history = { key: HISTORY, short: 'H', name: 'Patient history', color: '#dce9d9' };
    drawn = all.filter((p) => p.source !== 'observed' || observedBox.checked);
    active = [history, ...drawn].find((path) => path.key === selectedKey) || drawn[0] || history;
    selectedKey = active.key;
    drawLegend(history);
    drawInspector();
    drawPlot(history);
  }

  function update(state) {
    const previousLength = decoded.get(selectedKey)?.length ?? 0;
    const atTail = selectedIndex >= previousLength - 1;
    const changedCase = current?.caseId !== state.caseId;
    const changedPath = current?.activeKey !== state.activeKey;
    if (changedCase || (changedPath && selectedKey !== state.activeKey)) {
      selectedKey = state.activeKey;
      selectedIndex = 0;
    }
    if (state.compareKeys?.includes('observed') && !current?.compareKeys?.includes('observed'))
      observedBox.checked = true;
    current = state;
    all = chartPaths(state.paths, state.activeKey, state.compareKeys);
    decoded = new Map([[HISTORY, decodeEvents(state.prompt, state.vocabulary)]]);
    for (const path of all) {
      path.visible =
        path.key === state.activeKey && Number.isInteger(state.revealed)
          ? path.ids.slice(0, state.revealed)
          : path.ids;
      decoded.set(
        path.key,
        decodeEvents([...state.prompt, ...path.visible], state.vocabulary).filter(
          (event) => event.end > state.prompt.length,
        ),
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
    }
    draw();
  }

  eventSelect.addEventListener('change', () => selectEvent(Number(eventSelect.value)));
  previous.addEventListener('click', () => selectEvent(selectedIndex - 1));
  next.addEventListener('click', () => selectEvent(selectedIndex + 1));
  observedBox.addEventListener('change', () => {
    if (!observedBox.checked && selectedKey === 'observed') {
      selectedKey = current.activeKey;
      selectedIndex = 0;
    }
    draw();
  });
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
    destroy() {
      observer.disconnect();
      panel.remove();
    },
  };
}
