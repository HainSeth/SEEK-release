import { patientProfiles } from './patient-profiles.js';

// Per-patient estimates use the same saved trajectories for every task.
function el(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function selectControl(labelText, options, value) {
  const label = el('label', labelText);
  const select = el('select');
  for (const [key, name] of options) select.append(new Option(name, String(key)));
  select.value = String(value);
  label.append(select);
  return { label, select };
}

function dayText(value) {
  if (!Number.isFinite(value)) return '';
  if (value === 0) return 'At the start of follow-up';
  if (value < 1) return 'During the first day';
  return 'Day ' + Number(value.toFixed(1));
}

function statusText(status, observed) {
  if (status === 'present') return observed ? 'Observed' : 'Present';
  if (status === 'absent') return 'Absent';
  return 'Unresolved';
}

function statusClass(status) {
  if (status === 'present') return 'mt-yes';
  if (status === 'absent') return 'mt-no';
  return 'mt-incomplete';
}

function addHeading(row, text, scope) {
  const th = el('th', text);
  th.scope = scope;
  row.append(th);
  return th;
}

function percent(numerator, denominator) {
  if (!denominator) return null;
  return Math.round(100 * numerator / denominator);
}

function helpBlock(tasks) {
  const details = el('details');
  details.append(el('summary', 'Patient histories, outcome definitions and denominators'));
  details.append(el('p', 'Age is calculated from the synthetic birth and discharge dates. Visit descriptions use records linked to that ED encounter through discharge. Earlier conditions come from entries dated before the encounter began. SEEK-T received up to 1,024 recent tokens from the patient’s history.'));
  details.append(el('p', 'Each outcome is counted once per trajectory. A visit, an A1c measurement, and a diagnosis can all occur in the same future. The study uses event order and elapsed-time tokens to estimate when a generated event occurs.'));
  const defs = el('ul', null, 'mt-definitions');
  for (const task of tasks) {
    const li = el('li');
    li.append(el('strong', task.label + '. '), document.createTextNode(task.description));
    defs.append(li);
  }
  details.append(defs);
  details.append(el('p', 'The estimate is the number of draws with the event divided by the number with a known outcome. An early event counts even if the path ends before the horizon. A path with insufficient follow-up and no event contributes to the unresolved count. The possible range assigns every unresolved draw first to absence, then to presence.'));
  return details;
}

export function mountMultitask(host, data) {
  const { patients, horizons, tasks, classify } = data;
  const section = el('section', null, 'mt-workbench');
  section.setAttribute('aria-labelledby', 'mt-title');
  const intro = el('div', null, 'mt-intro');
  const heading = el('h2', 'One patient, several outcomes');
  heading.id = 'mt-title';
  const introText = 'Choose a synthetic patient after an emergency visit. A single set of SEEK-T continuations answers every question below. Compare the estimates with what happened in that patient’s record.';
  intro.append(heading, el('p', introText));
  section.append(intro);
  if (!patients.length || !horizons.length || !tasks.length) {
    section.append(el('p', 'No patient trajectories are available for this release.'));
    host.replaceChildren(section);
    return;
  }

  let patient = patients[0];
  let horizon = horizons.includes(30) ? 30 : horizons[0];
  let selectedRun = 0;
  let scored = [];

  const controls = el('div', null, 'mt-control-bar');
  function profileAge(profile) {
    const years = profile.age.match(/^(\d+) years?$/);
    return years ? 'Age ' + years[1] : 'Age ' + profile.age;
  }

  const choices = patients.map(p => {
    const profile = patientProfiles[p.sourceCaseId];
    return [p.id, profile ? [p.label, profile.title, profileAge(profile)].join(' · ') : p.label];
  });
  const patientControl = selectControl('Synthetic patient', choices, patient.id);
  const horizonControl = selectControl('Prediction horizon', horizons.map(h => [h, h + ' days']), horizon);
  controls.append(patientControl.label, horizonControl.label);
  const caseNote = el('div', '', 'mt-case-note');
  section.append(controls, caseNote);

  const panel = el('div', null, 'mt-table-wrap');
  const table = el('table', null, 'mt-outcomes');
  const caption = el('caption', '', 'sr-only');
  const head = table.createTHead().insertRow();
  const tbody = table.createTBody();
  for (const name of ['Outcome', 'Sampled futures', 'Observed record']) addHeading(head, name, 'col');
  table.prepend(caption);
  panel.append(table);
  const countsNote = el('p', '', 'mt-counts-note');
  section.append(panel, countsNote);

  const inspect = el('div', null, 'mt-inspect');
  const inspectLead = el('div');
  const inspectHeading = el('h3', 'Inspect one trajectory');
  const pick = selectControl('Sampled trajectory', [], 0);
  pick.label.className = 'mt-run-label';
  inspectLead.append(inspectHeading, pick.label);
  const evidence = el('ul', '', 'mt-path-evidence');
  inspect.append(inspectLead, evidence);
  section.append(inspect, helpBlock(tasks));

  const live = el('p', null, 'sr-only');
  live.setAttribute('role', 'status');
  section.append(live);

  function setChoices() {
    pick.select.replaceChildren();
    patient.runs.forEach((_, i) => {
      pick.select.append(new Option('Draw ' + (i + 1) + ' of ' + patient.runs.length, String(i)));
    });
    selectedRun = 0;
    pick.select.value = '0';
  }

  function renderEvidence(announce = false) {
    evidence.replaceChildren();
    evidence.setAttribute('aria-label', 'Outcome contributions of draw ' + (selectedRun + 1));
    if (!patient.runs.length) {
      evidence.append(el('li', 'No sampled trajectories.'));
      return;
    }
    for (const { task, runs } of scored) {
      const result = runs[selectedRun];
      const li = el('li');
      const mark = el('span', result.status === 'present' ? '●' : result.status === 'unknown' ? '◌' : '○', 'mt-match ' + statusClass(result.status));
      mark.setAttribute('aria-hidden', 'true');
      const event = el('span', task.label);
      const when = result.status === 'present' && dayText(result.hitDay);
      event.append(el('small', statusText(result.status, false) + (when ? ' · ' + when : '')));
      li.append(mark, event);
      evidence.append(li);
    }
    if (announce) live.textContent = 'Showing draw ' + (selectedRun + 1) + ' for ' + patient.label + ' at ' + horizon + ' days.';
  }

  function renderSummary(announce = false) {
    scored = tasks.map(task => ({
      task, runs: patient.runs.map(path => classify(path, task.key, horizon)),
      observed: classify(patient.observed, task.key, horizon),
    }));
    const n = patient.runs.length;
    // Labeling options with the number of hits makes rare, informative paths
    // easy to find while keeping the selected draw stable across horizons.
    Array.from(pick.select.options).forEach((option, i) => {
      const hits = scored.filter(({ runs }) => runs[i].status === 'present').length;
      option.textContent = `Draw ${i + 1} of ${n} · ${hits} ${hits === 1 ? 'outcome' : 'outcomes'} present`;
    });
    let anyUnknown = false;
    const profile = patientProfiles[patient.sourceCaseId];
    caseNote.replaceChildren();
    if (profile) {
      caseNote.append(el('h3', profile.title, 'mt-profile-title'),
        el('p', profileAge(profile) + ' at discharge · ' + profile.month, 'mt-profile-meta'),
        el('p', profile.summary, 'mt-profile-story'));
    }
    if (patient.history) caseNote.append(el('p', patient.history, 'mt-profile-counts'));
    caption.textContent = patient.label + ', ' + horizon + '-day outcomes across ' + n + ' SEEK-T draws.';
    tbody.replaceChildren();
    for (const { task, runs, observed } of scored) {
      const hits = runs.filter(result => result.status === 'present').length;
      const unknown = runs.filter(result => result.status === 'unknown').length;
      anyUnknown ||= unknown > 0;
      const known = n - unknown;
      const estimate = percent(hits, known);
      const row = tbody.insertRow();
      addHeading(row, task.label, 'row');

      const sampled = row.insertCell();
      const frequency = el('div', null, 'mt-frequency');
      const value = el('strong', estimate == null ? 'Unknown' : estimate + '%');
      frequency.append(value);
      if (estimate != null) {
        const meter = el('span', null, 'mt-meter');
        meter.setAttribute('aria-hidden', 'true');
        const fill = el('span');
        fill.style.width = estimate + '%';
        meter.append(fill);
        frequency.append(meter);
      }
      sampled.append(frequency);
      const supporting = el('small', hits + ' / ' + known + ' known draws', 'mt-support');
      if (unknown) supporting.append(el('span', unknown + ' unresolved of ' + n + ' · range ' +
        percent(hits, n) + '–' + percent(hits + unknown, n) + '%'));
      sampled.append(supporting);

      const actual = row.insertCell();
      const status = el('span', statusText(observed.status, true), 'mt-observed ' + statusClass(observed.status));
      actual.append(status);
      if (observed.status === 'present' && dayText(observed.hitDay)) {
        actual.append(el('small', dayText(observed.hitDay), 'mt-support'));
      }
    }
    countsNote.textContent = 'All outcomes use the same ' + n + ' draws. ' + (anyUnknown
      ? 'Percentages use draws with known outcomes. The range shows the limits if every unresolved draw lacked or contained the event.'
      : 'The observed column follows one synthetic patient record.');
    renderEvidence();
    if (announce) live.textContent = caption.textContent;
  }

  patientControl.select.addEventListener('change', () => {
    patient = patients.find(p => String(p.id) === patientControl.select.value);
    setChoices();
    renderSummary(true);
  });
  horizonControl.select.addEventListener('change', () => {
    horizon = Number(horizonControl.select.value);
    renderSummary(true);
  });
  pick.select.addEventListener('change', () => {
    selectedRun = Number(pick.select.value);
    renderEvidence(true);
  });

  setChoices();
  renderSummary();
  host.replaceChildren(section);
}
