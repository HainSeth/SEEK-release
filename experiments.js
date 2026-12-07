import {mountPopulation} from './lab/population-view.js';
import {mountMultitask} from './lab/multitask-view.js';
import {prepareForecasts} from './lab/forecast-analytics.js';

const el = id => document.getElementById(id);
const panelNames = ['population', 'patient'];
const requestedPatient = new URLSearchParams(window.location.search).get('patient');
let pendingPatientData;

function mountPatientWhenVisible() {
  const panel = el('patient');
  if (!pendingPatientData || panel.hidden) return;
  mountMultitask(panel, pendingPatientData, requestedPatient);
  pendingPatientData = null;
}

function openPanel(name) {
  for (const key of panelNames) el(key).hidden = key !== name;
  for (const link of document.querySelectorAll('.forecast-switch a'))
    link.setAttribute('aria-current', String(link.dataset.panel === name));
  mountPatientWhenVisible();
}
function route() {
  if (window.location.hash === '#patient' || (!window.location.hash && requestedPatient)) openPanel('patient');
  else if (!window.location.hash || window.location.hash === '#population') openPanel('population');
}
openPanel('population');
route();
window.addEventListener('hashchange', route);
window.addEventListener('popstate', route);
for (const link of document.querySelectorAll('.forecast-switch a')) {
  link.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
    event.preventDefault();
    if (window.location.hash !== link.hash) history.pushState(null, '', link.hash);
    openPanel(link.dataset.panel);
  });
}

async function asset(name) {
  const response = await fetch(new URL('./lab/' + name, import.meta.url));
  if (!response.ok) throw new Error('Could not load ' + name);
  return response.json();
}
function showRetry(status, message, retry) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = 'Try again';
  button.addEventListener('click', retry, {once:true});
  status.hidden = false;
  status.replaceChildren(document.createTextNode(message + ' '), button);
}

async function loadForecasts() {
  const status = el('forecast-status');
  status.textContent = 'Loading the sampled futures…';
  try {
    const raw = await asset('forecast-samples.json');
    const data = prepareForecasts(raw);
    el('forecast-sample-count').textContent = data.patients.reduce((n, p) => n + p.runs.length, 0).toLocaleString('en-US');
    el('forecast-cohort-count').textContent = data.patients.length + ' held-out synthetic patients × ' + raw.drawsPerPatient + ' futures';
    mountPopulation(el('population'), data);
    pendingPatientData = data;
    mountPatientWhenVisible();
    status.hidden = true;
  } catch (error) {
    console.error(error);
    showRetry(status, 'The forecast experiments could not load.', loadForecasts);
  }
}

const questions = {
  ed_revisit:'ED revisit after ED discharge', post_ed_hospitalization:'Hospital admission after ED discharge',
  inpatient_readmission:'Readmission after inpatient discharge', post_inpatient_acute_care_reutilization:'Acute care after inpatient discharge',
  acute_care_utilization:'Acute care after an ambulatory visit',
  type_2_diabetes:'Type 2 diabetes', ckd_stage3_plus:'Chronic kidney disease, stage 3 or higher',
  heart_failure:'Heart failure', major_ascvd_event:'Major atherosclerotic cardiovascular event',
};
async function loadBenchmark() {
  const status = el('benchmark-status');
  status.textContent = 'Loading published comparisons…';
  try {
    const {rows} = await asset('forecast-benchmarks.json');
    const windowSelect = el('benchmark-window'), measure = el('benchmark-measure');
    const days = [...new Set(rows.map(row => row.days))].sort((a,b) => a - b);
    windowSelect.replaceChildren(...days.map(day => new Option(day >= 365 ?
      (day / 365) + '-year disease risk' : day + '-day utilization', String(day))));
    function render() {
      const horizon = Number(windowSelect.value), metric = measure.value;
      el('benchmark-description').textContent = metric === 'auroc' ?
        'AUROC measures how often the model ranks a case with the outcome above one without it.' :
        'AUPRC summarizes precision and recall over score thresholds. Its baseline depends on how common the outcome is.';
      el('benchmark-caption').textContent = measure.selectedOptions[0].textContent + ' · ' + windowSelect.selectedOptions[0].textContent;
      const ordered = rows.filter(row => row.days === horizon).sort((a,b) =>
        Object.keys(questions).indexOf(a.outcome) - Object.keys(questions).indexOf(b.outcome));
      el('benchmark-rows').replaceChildren(...ordered.map(row => {
        const tr = document.createElement('tr'), name = document.createElement('th');
        name.scope = 'row'; name.textContent = questions[row.outcome]; tr.append(name);
        const scores = row[metric];
        function signed(n) { return (n < 0 ? '−' : '+') + Math.abs(n).toFixed(3); }
        for (const value of [row.cases.toLocaleString('en-US'),scores.seek.toFixed(3),scores.xgb.toFixed(3),
          signed(scores.delta) + ' (' + signed(scores.low) + ', ' + signed(scores.high) + ')']) {
          const cell = document.createElement('td'); cell.textContent = value; tr.append(cell);
        }
        return tr;
      }));
    }
    windowSelect.addEventListener('change', render);
    measure.addEventListener('change', render);
    render();
    status.hidden = true;
    el('benchmark-view').hidden = false;
  } catch (error) {
    console.error(error);
    showRetry(status, 'The published comparisons could not load.', loadBenchmark);
  }
}
loadForecasts();
loadBenchmark();
