// One draw per patient, with every covered trajectory for that patient equally
// likely. Discrete convolution gives the workload distribution without sampling
// the cohort again or enumerating every possible combination of trajectories.
export function sumDistribution(samples) {
  let pmf = [1];
  for (const counts of samples) {
    const frequency = new Map();
    let maximum = 0;
    for (const count of counts) {
      frequency.set(count, (frequency.get(count) || 0) + 1);
      maximum = Math.max(maximum, count);
    }
    const next = new Float64Array(pmf.length + maximum);
    for (const [count, times] of frequency) {
      const chance = times / counts.length;
      for (let total = 0; total < pmf.length; total++) next[total + count] += chance * pmf[total];
    }
    pmf = next;
  }
  return pmf;
}

function workloadCohort(data, key, days) {
  const forecastable = [];
  for (const patient of data.patients) {
    const covered = patient.runs.filter(path => data.covered(path, days));
    if (!covered.length) continue;
    const counts = covered.map(path => data.counts(path, key, days));
    const observed = patient.observed && data.covered(patient.observed, days)
      ? data.counts(patient.observed, key, days) : null;
    forecastable.push({ counts, observed, draws: patient.runs.length });
  }
  const matched = forecastable.filter(patient => patient.observed !== null);
  const cohort = matched.length ? matched : forecastable;
  return {
    size: cohort.length,
    pmf: sumDistribution(cohort.map(patient => patient.counts)),
    observed: matched.length ? matched.reduce((sum, patient) => sum + patient.observed, 0) : null,
    eligibleDraws: cohort.reduce((sum, patient) => sum + patient.counts.length, 0),
    totalDraws: cohort.reduce((sum, patient) => sum + patient.draws, 0),
  };
}

function quantile(pmf, q) {
  let cumulative = 0;
  for (let i = 0; i < pmf.length; i++) {
    cumulative += pmf[i];
    if (cumulative >= q) return i;
  }
  return pmf.length - 1;
}

function percent(fraction) {
  if (fraction > 0 && fraction < 0.001) return '<0.1%';
  if (fraction > 0.999 && fraction < 1 - 1e-12) return '>99.9%';
  return new Intl.NumberFormat('en', {style:'percent', maximumFractionDigits:1}).format(fraction);
}

const svgNS = 'http://www.w3.org/2000/svg';
function svgElement(tag, attributes, text) {
  const element = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

// Use equal-width count bins at smaller widths. A bin crossing the limit is
// stacked with its exact within-limit and over-limit probability masses.
function distributionChart(container, cohort, limit, unit) {
  const { pmf, observed } = cohort;
  const width = Math.max(240, Math.round(container.getBoundingClientRect().width) || 640);
  const height = 225;
  const plot = { left:44, right:width - 14, top:31, bottom:181 };
  const domainEnd = Math.max(pmf.length - 1, observed ?? 0, 1);
  const binsWanted = Math.max(6, Math.floor((plot.right - plot.left) / 13));
  const step = Math.max(1, Math.ceil((domainEnd + 1) / binsWanted));
  const bins = Array.from({length:Math.ceil((domainEnd + 1) / step)}, (_, i) => ({start:i * step, within:0, over:0}));
  pmf.forEach((chance, count) => {
    bins[Math.floor(count / step)][count > limit ? 'over' : 'within'] += chance;
  });
  const maxMass = Math.max(...bins.map(bin => bin.within + bin.over));
  const ceiling = Math.min(1, Math.ceil(maxMass * 20) / 20 || 1);
  const chart = svgElement('svg', {viewBox:`0 0 ${width} ${height}`, role:'img', 'aria-label':`Distribution of total ${unit}. ${observed === null ? 'Observed workload unavailable.' : `Observed total ${observed}.`} Exact model probabilities are in the table below.`});
  const x = count => plot.left + (count + 0.5) * (plot.right - plot.left) / (bins.length * step);
  const y = p => plot.bottom - p * (plot.bottom - plot.top) / ceiling;
  for (const tick of [0, ceiling / 2, ceiling]) {
    chart.append(svgElement('line', {x1:plot.left, x2:plot.right, y1:y(tick), y2:y(tick), class:'pop-guide'}));
    chart.append(svgElement('text', {x:plot.left - 6, y:y(tick) + 4, 'text-anchor':'end', class:'pop-axis'}, percent(tick)));
  }
  const binWidth = (plot.right - plot.left) / bins.length;
  const barWidth = Math.max(1, Math.min(37, binWidth * 0.83));
  for (const [i, bin] of bins.entries()) {
    const left = plot.left + (i + 0.5) * binWidth - barWidth / 2;
    for (const [portion, bottom] of [['within', 0], ['over', bin.within]]) {
      if (bin[portion] <= 0) continue;
      const bar = svgElement('rect', {x:left, y:y(bin[portion] + bottom), width:barWidth, height:Math.max(0, y(bottom) - y(bin[portion] + bottom)), class:`pop-bar-${portion}`});
      const end = Math.min(domainEnd, bin.start + step - 1);
      const interval = end === bin.start ? String(bin.start) : `${bin.start}–${end}`;
      bar.append(svgElement('title', {}, `${interval} ${unit} · ${percent(bin.within + bin.over)}`));
      chart.append(bar);
    }
  }
  const tickSpacing = Math.max(1, Math.ceil(bins.length / Math.max(2, Math.floor((plot.right - plot.left) / 45))));
  for (let i = 0; i < bins.length; i += tickSpacing) {
    const count = bins[i].start;
    chart.append(svgElement('text', {x:x(count), y:plot.bottom + 17, 'text-anchor':'middle', class:'pop-axis'}, count));
  }
  if (observed !== null) {
    const xpos = x(observed);
    const labelX = Math.min(plot.right - 45, Math.max(plot.left + 45, xpos));
    chart.append(svgElement('line', {x1:xpos, x2:xpos, y1:plot.top, y2:plot.bottom, class:'pop-observed-line'}));
    chart.append(svgElement('path', {d:`M${xpos - 4},${plot.top - 5} l8,0 l-4,5 z`, class:'pop-observed'}));
    chart.append(svgElement('text', {x:labelX, y:plot.top - 11, 'text-anchor':'middle', class:'pop-observed-text'}, `Observed ${observed}`));
  }
  chart.append(svgElement('text', {x:(plot.left + plot.right) / 2, y:height - 5, 'text-anchor':'middle', class:'pop-axis-title'}, `Total ${unit} across the cohort`));
  container.replaceChildren(chart);
}

export function mountPopulation(host, data) {
  host.classList.add('pop-view');
  host.innerHTML = `
    <header class="pop-header"><h2>How many visits might this cohort generate?</h2>
      <p>Start each patient’s clock at their emergency department discharge. Choose a service and a follow-up window to see how often the cohort’s total workload exceeds a planning threshold.</p></header>
    <div class="pop-controls">
      <label>Workload<select data-control="workload"></select></label>
      <label>Follow-up after discharge<select data-control="horizon"></select></label>
      <div class="pop-limit-control"><label>Planning threshold<input data-control="limit" type="number" min="0" step="1" inputmode="numeric"></label>
        <input type="range" data-control="slider" min="0" step="1" aria-label="Adjust planning threshold"></div>
    </div>
    <p class="pop-metric-note"></p>
    <p class="pop-empty" hidden></p>
    <div class="pop-results" hidden>
      <div class="pop-result-grid">
        <figure class="pop-figure"><figcaption>Distribution of cohort workload</figcaption>
          <div class="pop-chart"></div>
          <div class="pop-legend"><span>At or below threshold</span><span>Above threshold</span></div>
        </figure>
        <div class="pop-summary" role="status" aria-live="polite" aria-atomic="true">
          <h3>Chance of exceeding the threshold</h3><strong class="pop-probability"></strong>
          <p class="pop-over-label"></p>
          <dl><div><dt>Model mean</dt><dd data-value="mean"></dd></div><div><dt>Middle 90% of model totals</dt><dd data-value="interval"></dd></div><div><dt>Observed total</dt><dd data-value="observed"></dd></div></dl>
        </div>
      </div>
      <p class="pop-coverage"></p>
      <details class="pop-method"><summary>How the cohort totals are calculated</summary><p class="pop-method-text"></p></details>
      <details class="pop-table"><summary>Probabilities by total workload</summary>
        <div class="pop-table-wrap"><table><thead><tr><th scope="col">Total</th><th scope="col">Model probability</th></tr></thead><tbody></tbody></table></div>
      </details>
    </div>`;
  const query = selector => host.querySelector(selector);
  const service = query('[data-control="workload"]');
  const horizon = query('[data-control="horizon"]');
  const limitInput = query('[data-control="limit"]');
  const slider = query('[data-control="slider"]');
  const limits = new Map();
  let metric;
  let days;
  let cohort;
  let limit = 0;

  function renderLimit() {
    const unit = metric.unit || 'events';
    const over = cohort.pmf.reduce((sum, chance, count) => sum + (count > limit ? chance : 0), 0);
    slider.setAttribute('aria-valuetext', `${limit} ${unit}`);
    query('.pop-probability').textContent = percent(over);
    const thresholdUnit = limit === 1 ? unit.replace(/s$/, '') : unit;
    query('.pop-over-label').textContent = `Model probability above a threshold of ${limit} ${thresholdUnit} across the cohort in ${days} days.`;
    distributionChart(query('.pop-chart'), cohort, limit, unit);
  }

  function renderCohort() {
    days = Number(horizon.value);
    metric = data.workloads.find(item => item.key === service.value);
    cohort = workloadCohort(data, metric.key, days);
    query('.pop-metric-note').textContent = metric.description;
    query('.pop-empty').hidden = cohort.size > 0;
    query('.pop-results').hidden = !cohort.size;
    limitInput.disabled = slider.disabled = !cohort.size;
    if (!cohort.size) {
      query('.pop-empty').textContent = `No model continuation covers ${days} days for this cohort, so a workload distribution is unavailable.`;
      return;
    }
    const unit = metric.unit || 'events';
    const mean = cohort.pmf.reduce((sum, chance, count) => sum + count * chance, 0);
    limit = limits.get(`${metric.key}/${days}`) ?? Math.round(mean);
    limitInput.value = limit;
    slider.max = Math.max(1, cohort.pmf.length - 1, cohort.observed ?? 0, limit);
    slider.value = limit;
    query('[data-value="mean"]').textContent = mean.toFixed(1);
    query('[data-value="interval"]').textContent = `${quantile(cohort.pmf, 0.05)}–${quantile(cohort.pmf, 0.95)}`;
    query('[data-value="observed"]').textContent = cohort.observed === null ? 'Unavailable' : cohort.observed;
    query('.pop-coverage').textContent = `${cohort.size} of ${data.patients.length} patients included. ${cohort.eligibleDraws.toLocaleString('en')} of ${cohort.totalDraws.toLocaleString('en')} model continuations for these patients cover ${days} days.`;
    const matching = cohort.observed === null ? 'Observed follow-up is unavailable for this comparison.' : 'The observed total counts the same event for the same patients over the same follow-up window.';
    query('.pop-method-text').textContent = `Each patient contributes one of their model continuations that covers ${days} days. Each eligible continuation for that patient has equal weight. Changing the follow-up window can change which paths qualify. The distribution combines all possible totals under independent sampling across patients. The starting threshold is the model mean rounded to a whole number. Repeated visits within a trajectory contribute separately. ${matching} Each patient’s window starts at their own discharge. Model event times approximate the elapsed time encoded by the model’s time tokens.`;
    const rows = [];
    const largestTotal = Math.max(cohort.observed ?? 0, cohort.pmf.length - 1);
    for (let count = 0; count <= largestTotal; count++) {
      const chance = cohort.pmf[count] || 0;
      if (!chance && count !== cohort.observed) continue;
      const row = document.createElement('tr');
      const total = document.createElement('th');
      total.scope = 'row';
      total.textContent = String(count);
      const probability = document.createElement('td');
      probability.textContent = percent(chance);
      row.append(total, probability);
      rows.push(row);
    }
    query('.pop-table th').textContent = `Total ${unit}`;
    query('.pop-table tbody').replaceChildren(...rows);
    renderLimit();
  }

  service.replaceChildren(...data.workloads.map(item => new Option(item.label, item.key)));
  horizon.replaceChildren(...data.horizons.map(day => new Option(`${day} days`, String(day))));
  if (data.horizons.includes(30)) horizon.value = '30';
  service.addEventListener('change', renderCohort);
  horizon.addEventListener('change', renderCohort);
  function changeLimit(event) {
    const value = event.target.valueAsNumber;
    if (!Number.isSafeInteger(value) || value < 0) return;
    limit = value;
    limits.set(`${metric.key}/${days}`, value);
    slider.max = Math.max(1, cohort.pmf.length - 1, cohort.observed ?? 0, value);
    slider.value = value;
    limitInput.value = value;
    renderLimit();
  }
  limitInput.addEventListener('input', changeLimit);
  slider.addEventListener('input', changeLimit);
  limitInput.addEventListener('change', () => { limitInput.value = limit; });
  renderCohort();
  const resize = new ResizeObserver(() => {
    if (cohort?.size) distributionChart(query('.pop-chart'), cohort, limit, metric.unit || 'events');
  });
  resize.observe(query('.pop-chart'));
  return () => resize.disconnect();
}
