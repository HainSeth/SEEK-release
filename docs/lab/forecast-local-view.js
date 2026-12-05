// This panel is loaded only if an archived patient trace is unavailable.
// Input files and newly sampled histories are processed in this browser.
function el(tag, text, className) {
  const item = document.createElement(tag);
  if (text != null) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function action(text) {
  const button = el('button', text);
  button.type = 'button';
  return button;
}

export async function importForecastFile(file, patient, vocabulary) {
  if (!file || file.size === 0 || file.size > 2_000_000) {
    throw new Error('Choose a SEEK patient trace JSON file under 2 MB.');
  }
  let input;
  try { input = JSON.parse(await file.text()); }
  catch { throw new Error('This file could not be read as JSON.'); }
  if (input?.version !== 1 || input.patientId !== patient.id || !Array.isArray(input.draws) ||
      input.draws.length !== patient.runs.length) {
    throw new Error('Choose the reproduced trace for ' + patient.label + ', containing all ' + patient.runs.length + ' draws.');
  }
  const {summarizeLocalDraw} = await import('./forecast-local-sampling.js');
  const draws = input.draws.map((raw, index) => {
    const expected = patient.runs[index];
    const invalid = () => new Error('Draw ' + (index + 1) + ' differs from the archived token count, clock, or outcome record.');
    if (!Array.isArray(raw?.ids) || raw.ids.length !== expected.tokens || raw.ids.length > 512 ||
        raw.ids.some(id => !Number.isInteger(id) || id < 0 || id >= vocabulary.length)) throw invalid();
    const {trace, summary} = summarizeLocalDraw(raw.ids, vocabulary);
    const changes = trace.elapsedSeconds.flatMap((time, pos, times) => time !== (times[pos - 1] ?? 0) ? [[pos, time]] : []);
    const spans = trace.events.map(({start, end, key}) => [start, end, key]);
    if (JSON.stringify(raw.clock) !== JSON.stringify(changes) ||
        JSON.stringify(raw.events) !== JSON.stringify(spans) ||
        JSON.stringify(summary.events) !== JSON.stringify(expected.events) ||
        summary.status !== expected.status || summary.coverageDays !== expected.coverageDays ||
        summary.clockDays !== expected.clockDays) throw invalid();
    return trace;
  });
  return {patientId:patient.id, draws};
}

async function newSample({patient, vocabulary, checkpointFile, signal, onProgress}) {
  const [{loadForecastPrompt}, {replayForecasts}] = await Promise.all([
    import('./forecast-prompt.js'), import('./forecast-replay.js'),
  ]);
  const prompt = await loadForecastPrompt(patient.id, {signal});
  if (signal.aborted) throw new DOMException('Sampling canceled.', 'AbortError');
  return replayForecasts({patientId:patient.id, prompt, vocabulary, checkpointFile, signal, onProgress});
}

function describeProgress(value) {
  if (value.phase === 'loading') return 'Reading and verifying SEEK-T · ' + Math.round(value.loaded * 100 / value.total) + '%';
  if (value.phase === 'prefill') return 'Reading the patient history' + (value.total ? ' · ' + value.loaded + '/' + value.total + ' tokens' : '') + '…';
  if (value.phase === 'generating') return 'Sampling draw ' + Math.min(value.draw + 1, value.draws) + ' of ' + value.draws + ' · ' + value.tokens + ' tokens generated';
  return 'Preparing local sampling…';
}

export function mountForecastFallback(host, {patient, language, onResult, onRetry, sample = newSample}) {
  let operation = null, disposed = false;
  const title = el('h4', 'Archived token paths unavailable');
  const explanation = el('p', 'The table shows the archived outcome estimates. To inspect tokens, sample 32 new futures from this patient’s public benchmark history or open a trace you reproduced locally.');
  const actions = el('div', null, 'mh-local-actions');
  const start = action('Sample 32 new futures');
  const open = action('Open local trace');
  const retry = action('Retry saved paths');
  const traceInput = el('input');
  traceInput.type = 'file'; traceInput.accept = '.json,application/json';
  traceInput.hidden = true;
  open.addEventListener('click', () => traceInput.click());
  retry.addEventListener('click', onRetry);
  actions.append(start, open, retry, traceInput);

  const options = el('details');
  options.append(el('summary', 'Local sampling details'));
  options.append(el('p', 'Sampling reads the public benchmark case and uses a verified SEEK-T checkpoint (26 MB). Choose your own copy below or download it when sampling starts. A new random seed generates the 32 draws shown in the heatmap and patient table.'));
  const fileLabel = el('label', 'Use a downloaded SEEK-T checkpoint (optional) ');
  const checkpoint = el('input'); checkpoint.type = 'file'; checkpoint.accept = '.safetensors';
  fileLabel.append(checkpoint); options.append(fileLabel);

  const guide = el('a', 'Reproduce the archived traces');
  guide.href = 'https://github.com/eotles/SEEK-release/blob/main/docs/project-page.md#forecast-experiments';
  const source = el('p', null, 'mh-local-guide'); source.append(guide);
  const progress = el('div', null, 'mh-local-progress');
  const message = el('span');
  message.setAttribute('role', 'status'); message.setAttribute('aria-live', 'polite');
  const bar = el('progress'); bar.setAttribute('aria-label', 'Local operation progress'); bar.hidden = true;
  const cancel = action('Cancel'); cancel.hidden = true;
  progress.append(message, bar, cancel);
  host.replaceChildren(title, explanation, actions, options, progress, source);

  function running(value) {
    start.disabled = open.disabled = retry.disabled = checkpoint.disabled = value;
    cancel.hidden = bar.hidden = !value;
    bar.removeAttribute('value');
  }
  function begin(text) {
    operation?.abort();
    operation = new AbortController();
    running(true); message.textContent = text;
    return operation;
  }
  function valid(controller) { return !disposed && operation === controller && !controller.signal.aborted; }
  function finishError(controller, error) {
    if (!valid(controller)) return;
    message.textContent = error?.message || 'The local operation could not finish. Try again or use the reproduction guide.';
    running(false); operation = null;
  }
  cancel.addEventListener('click', () => {
    operation?.abort(); operation = null;
    message.textContent = 'Canceled. The archived outcome estimates are still displayed.';
    running(false); start.focus();
  });

  start.addEventListener('click', async () => {
    const controller = begin('Loading the public benchmark history…');
    try {
      const terms = await language();
      if (!valid(controller)) return;
      const result = await sample({
        patient, vocabulary:terms.vocabulary, checkpointFile:checkpoint.files?.[0], signal:controller.signal,
        onProgress(value) {
          if (!valid(controller)) return;
          message.textContent = describeProgress(value);
          if (value.phase === 'loading' && value.total > 0) { bar.max = value.total; bar.value = value.loaded; }
          else if (value.phase === 'generating') { bar.max = value.draws; bar.value = value.draw; }
          else if (value.phase === 'prefill' && value.total > 0) { bar.max = value.total; bar.value = value.loaded; }
          else bar.removeAttribute('value');
        },
      });
      if (!valid(controller)) return;
      if (!Array.isArray(result.summaries) || result.summaries.length !== patient.runs.length ||
          result.patientId !== patient.id || !Number.isInteger(result.seed)) throw new Error('Incomplete browser sample.');
      onResult({ ...terms, trace:result, runs:result.summaries, mode:'fresh', seed:result.seed });
    } catch (error) { finishError(controller, error); }
  });
  traceInput.addEventListener('change', async () => {
    const file = traceInput.files?.[0]; traceInput.value = '';
    if (!file) return;
    const controller = begin('Checking the selected file against the original outcome summaries…');
    try {
      const terms = await language();
      if (!valid(controller)) return;
      const trace = await importForecastFile(file, patient, terms.vocabulary);
      if (valid(controller)) onResult({ ...terms, trace, runs:patient.runs, mode:'import' });
    } catch (error) { finishError(controller, error); }
  });

  return () => {
    disposed = true;
    operation?.abort();
    operation = null;
  };
}
