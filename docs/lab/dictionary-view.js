const element = (tag, value, className) => {
  const node = document.createElement(tag);
  node.textContent = value ?? '';
  if (className) node.className = className;
  return node;
};
const categoryNames = {
  age_start: 'Age and first-visit year', chief_complaint: 'Reason for visit',
  chief_complaint_body_location: 'Symptom location', department_specialty: 'Department specialty',
  diagnosis: 'Diagnosis', encounter_end: 'Encounter end', encounter_start: 'Encounter start',
  medication: 'Medication', numeric_lab: 'Measurement', procedure: 'Procedure',
  quantile: 'Measurement bin', race: 'Race', sex: 'Sex', special: 'Record markers', time: 'Time gap',
};
const pageSize = 6;

export function mountDictionary(lookup, initialId) {
  const get = id => document.getElementById(id);
  const query = get('dict-query'), category = get('dict-category'), entry = get('dict-entry');
  const rows = get('dict-rows');
  let matches = lookup.rows, page = 0, selected = lookup.byId(initialId) || lookup.rows[0];
  for (const value of [...new Set(lookup.rows.map(row => row.category))].sort(
    (a, b) => categoryNames[a].localeCompare(categoryNames[b]),
  )) category.add(new Option(categoryNames[value], value));

  function tokenLink(id) {
    const a = element('a', 'ID ' + id); a.href = '#token-' + id;
    return a;
  }

  function codeList(codes) {
    const list = element('ul', '', 'dict-codes');
    for (const code of codes) {
      const item = element('li');
      item.append(element('strong', code.label), element('span', code.system + ' ' + code.code));
      const parts = element('span', '', 'dict-parts');
      code.ids.forEach((id, i) => {
        if (i) parts.append(document.createTextNode(' + '));
        parts.append(tokenLink(id));
      });
      item.append(parts);
      if (!code.fullyRepresentable) item.append(element('small', 'One code piece maps to the unknown token.'));
      list.append(item);
    }
    return list;
  }

  function drawEntry() {
    entry.replaceChildren();
    if (!selected) { entry.hidden = true; return; }
    entry.hidden = false;
    const row = selected;
    const stamp = element('div', '', 'dict-stamp');
    stamp.append(element('span', 'ID ' + row.id), element('span', categoryNames[row.category]));
    entry.append(stamp, element('h3', row.label), element('code', row.token, 'dict-spelling'));
    if (row.detail) entry.append(element('p', row.detail, 'dict-description'));
    const count = element('p', '', 'dict-frequency');
    count.append(element('strong', row.trainCount.toLocaleString('en-US')),
      document.createTextNode(' occurrences in serialized training histories'));
    entry.append(count);
    const groups = row.category === 'numeric_lab' ? lookup.measurementBins(row.token) : [];
    if (groups.length) {
      const thresholds = element('details', '', 'dict-disclosure');
      thresholds.append(element('summary', 'Fitted result bins'));
      for (const group of groups) {
        const table = element('table');
        table.append(element('caption', group.unit ? 'Unit · ' + group.unit : 'Unit unspecified'));
        const head = table.createTHead().insertRow();
        head.append(element('th', 'Token'), element('th', 'Value range'));
        const body = table.createTBody();
        for (const bin of group.bins) {
          const tr = body.insertRow();
          const value = element('td', bin.label); value.title = bin.exactLabel;
          tr.append(element('th', bin.token), value);
        }
        thresholds.append(table);
      }
      entry.append(thresholds);
    }
    if (['diagnosis', 'medication'].includes(row.category)) {
      const codes = lookup.codesForToken(row.id);
      if (codes.length) {
        const details = element('details', '', 'dict-disclosure');
        details.append(element('summary', 'Codes using this piece in the released cohort (' + codes.length + ')'), codeList(codes));
        entry.append(details);
      }
    }
  }

  function drawResults() {
    const start = page * pageSize;
    get('dict-count').textContent = matches.length ?
      (start + 1) + '–' + Math.min(start + pageSize, matches.length) + ' of ' + matches.length.toLocaleString('en-US') + ' tokens' : 'No matching tokens';
    rows.replaceChildren();
    for (const row of matches.slice(start, start + pageSize)) {
      const li = element('li'), button = element('button', '', 'dict-row');
      button.type = 'button';
      button.setAttribute('aria-pressed', String(row.id === selected?.id));
      button.append(element('span', '#' + row.id), element('span', row.label));
      button.addEventListener('click', () => { selected = row; drawResults(); drawEntry(); rows.children[matches.indexOf(row) - start]?.firstElementChild.focus({preventScroll:true}); });
      li.append(button); rows.append(li);
    }
    if (!matches.length) rows.append(element('li', 'Try another spelling or choose a different category.', 'lab-note'));
    const pages = Math.ceil(matches.length / pageSize);
    get('dict-page').textContent = pages ? 'Page ' + (page + 1) + ' of ' + pages : '';
    get('dict-prev').disabled = page === 0;
    get('dict-next').disabled = page + 1 >= pages;
  }

  function filter() {
    const search = query.value.trim();
    matches = lookup.search(search, category.value);
    page = 0;
    selected = matches[0];
    const hits = get('dict-code-hits');
    hits.replaceChildren();
    if (search.length >= 2 && ['all', 'diagnosis', 'medication'].includes(category.value)) {
      const codes = lookup.findCodes(search).filter(code => category.value === 'all' ||
        code.system === (category.value === 'diagnosis' ? 'ICD-10-CM' : 'ATC'));
      if (codes.length) {
        const details = element('details', '', 'dict-disclosure');
        details.open = codes.length === 1;
        details.append(element('summary', codes.length + (codes.length === 1 ? ' matching clinical code' : ' matching clinical codes') + ' in the released cohort'), codeList(codes));
        hits.append(details);
      }
    }
    drawResults(); drawEntry();
  }
  function goToId(scroll) {
    const match = /^#token-(\d+)$/.exec(window.location.hash);
    if (match) {
      const target = lookup.byId(Number(match[1]));
      if (!target) return;
      query.value = ''; category.value = 'all'; matches = lookup.rows;
      get('dict-code-hits').replaceChildren();
      selected = target;
    } else if (scroll) return;
    page = Math.floor(matches.indexOf(selected) / pageSize);
    drawResults(); drawEntry();
    if (match && scroll) { entry.focus({preventScroll: true}); entry.scrollIntoView({block:'nearest'}); }
  }
  query.addEventListener('input', filter);
  category.addEventListener('change', filter);
  get('dict-prev').addEventListener('click', () => { page--; selected = matches[page * pageSize]; drawResults(); drawEntry(); });
  get('dict-next').addEventListener('click', () => { page++; selected = matches[page * pageSize]; drawResults(); drawEntry(); });
  window.addEventListener('hashchange', () => goToId(true));
  // A second click on the same fragment also opens the entry after a new search.
  document.addEventListener('click', e => {
    const href = e.target.closest?.('a')?.getAttribute('href');
    if (href === window.location.hash && /^#token-\d+$/.test(href)) goToId(true);
  });
  get('dict-status').hidden = true;
  get('dict-workbench').hidden = false;
  goToId(Boolean(window.location.hash.match(/^#token-\d+$/)));
}
