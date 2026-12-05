// The middle lane carries the appended sequence. The two dashed branches stop
// at their original decisions, because the model did not consume those tokens.
export const STEPS_PER_PAGE = 6;

export function drawDecisions(graph, {first, count, steps, path, prompt, inspect, selected, lookup, percent, onPick, onLabel}) {
  const ns = 'http://www.w3.org/2000/svg';
  const lead = 72;
  const width = lead + 94 * count + 12;
  graph.setAttribute('viewBox', '0 0 ' + width + ' 146');
  graph.style.width = width + 'px';
  graph.style.minWidth = Math.min(width, 48 + 64 * count) + 'px';
  graph.replaceChildren();
  function svg(tag, attrs, content, parent = graph) {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (content !== undefined) node.textContent = content;
    parent.append(node);
    return node;
  }
  svg('text', {x:6, y:14, class:'gen-svg-step'}, first ? 'Prior step' : 'History');
  svg('line', {x1:8, x2:lead + 5, y1:79, y2:79, class:'gen-svg-input'});
  const tail = first ? [path[first - 1]] : prompt.slice(-2);
  tail.forEach((id, i) => {
    const x = 9 + i * 32;
    svg('circle', {cx:x, cy:79, r:3.4, fill:'#cfdfd5'});
    svg('text', {x:x - 4, y:96, class:'gen-svg-id'}, String(id));
  });
  for (let i = first; i < first + count; i++) {
    const x = lead + 5 + (i - first) * 94;
    const accepted = path[i];
    const options = steps[i].choices;
    svg('text', {x:x + 43, y:14, class:'gen-svg-step', 'text-anchor':'middle'}, 'Step ' + (i + 1));
    if (i === inspect) svg('line', {x1:x + 24, x2:x + 62, y1:19, y2:19, class:'gen-svg-underline'});
    if (!options) {
      svg('text', {x:x + 44, y:76, class:'gen-svg-step', 'text-anchor':'middle'}, 'Pending');
      continue;
    }
    const middle = accepted ?? options[0][0];
    const alternate = options.filter(([id]) => id !== middle);
    const rows = [[alternate[0], 44], [options.find(([id]) => id === middle), 79], [alternate[1], 114]];
    for (const [[id, p], y] of rows) {
      const taken = id === accepted;
      const active = i === inspect && id === selected;
      const label = lookup.byId(id).label;
      const hint = 'Step ' + (i + 1) + ', ' + label + ', ID ' + id + ', ' + percent(p) + (taken ? ', appended' : ', alternative');
      const group = svg('g', {role:'button', tabindex:0, 'aria-label':hint, 'data-step':i, 'data-id':id,
        class:'gen-node' + (taken ? ' gen-taken' : '') + (active ? ' gen-highlight' : '')});
      svg('title', {}, hint, group);
      svg('rect', {x:x + 27, y:y - 11, width:58, height:29, fill:'transparent'}, undefined, group);
      svg('path', {d:'M' + x + ' 79 C' + (x + 15) + ' 79 ' + (x + 19) + ' ' + y + ' ' + (x + 35) + ' ' + y}, undefined, group);
      if (taken && i < path.length) svg('path', {d:'M' + (x + 35) + ' 79 H' + (x + 94), class:'gen-through'}, undefined, group);
      svg('circle', {cx:x + 35, cy:y, r:4.5}, undefined, group);
      svg('text', {x:x + 41, y:y + (taken ? -6 : 4)}, String(id), group);
      group.addEventListener('mouseenter', () => onLabel(hint));
      group.addEventListener('focus', () => onLabel(hint));
      group.addEventListener('click', () => onPick(i, id));
      group.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          onPick(i, id);
        }
      });
    }
  }
}
