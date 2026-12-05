// Event days are relative to the individual patient's discharge. The endpoint
// is inclusive, and repeats count toward workload but only once toward risk.
const visits = ['ed', 'inpatient', 'ambulatory', 'urgent'];
const taskKeys = ['ed', 'inpatient', 'ambulatory', 'a1c', 'sinusitis'];
const titles = {
  ed: 'Emergency department revisit', inpatient: 'Hospital admission', ambulatory: 'Ambulatory visit',
  a1c: 'Hemoglobin A1c measurement', sinusitis: 'Chronic sinusitis diagnosis recorded',
};

export function prepareForecasts(raw) {
  if (raw.version !== 1 || !raw.patients?.length || !raw.horizons?.length ||
      !Number.isInteger(raw.drawsPerPatient) || raw.drawsPerPatient < 1)
    throw new Error('Unsupported forecast data');
  const definitions = new Map(raw.outcomes.map(outcome => [outcome.id, outcome]));
  for (const key of [...visits, ...taskKeys]) if (!definitions.has(key))
    throw new Error('Missing forecast outcome ' + key);
  if (!raw.horizons.every((days, index) => Number.isInteger(days) && days > (raw.horizons[index - 1] ?? 0)))
    throw new Error('Invalid forecast horizons');
  const maxDays = raw.horizons.at(-1);
  function validatePath(path) {
    if (!Number.isFinite(path?.coverageDays) || path.coverageDays < 0 || !Array.isArray(path.events) ||
        !path.events.every(([day, key]) => Number.isFinite(day) && day > 0 &&
          day <= Math.min(maxDays, path.coverageDays) && definitions.has(key)))
      throw new Error('Invalid event or coverage in forecast data');
    return path;
  }
  const patients = raw.patients.map(patient => {
    if (patient.draws.length !== raw.drawsPerPatient) throw new Error('Unexpected number of draws');
    return {
      id: patient.id, sourceCaseId: patient.sourceCaseId, label: patient.label, history: patient.context,
      promptLength: patient.inputTokens, runs: patient.draws.map(validatePath),
      observed: validatePath(patient.observed),
    };
  });
  if (new Set(patients.map(patient => patient.id)).size !== patients.length) throw new Error('Duplicate patient');
  const tasks = taskKeys.map(key => ({key, label: titles[key], description: definitions.get(key).definition}));
  const workloads = [
    {key:'visits', label:'All four services', unit:'visits', description:'Emergency, inpatient, ambulatory (including outpatient and wellness), and urgent care encounters. Repeat visits by the same patient each count.'},
    {key:'ed', label:'Emergency department revisits', unit:'visits', description:'Every emergency encounter beginning after discharge.'},
    {key:'inpatient', label:'Hospital admissions', unit:'admissions', description:'Every inpatient encounter beginning after discharge.'},
    {key:'ambulatory', label:'Ambulatory visits', unit:'visits', description:'Every ambulatory, outpatient, or wellness encounter beginning after discharge.'},
    {key:'urgent', label:'Urgent care visits', unit:'visits', description:'Every encounter coded as urgent care after discharge.'},
  ];
  const covered = (path, horizon) => Number.isFinite(path?.coverageDays) && path.coverageDays >= horizon;
  function counts(path, key, horizon) {
    return path.events.reduce((sum, [day, event]) => sum + Number(day <= horizon &&
      (key === 'visits' ? visits.includes(event) : key === event)), 0);
  }
  function classify(path, key, horizon) {
    let hitDay = null;
    for (const [day, event] of path?.events ?? []) {
      if (event === key && day <= horizon && (hitDay === null || day < hitDay)) hitDay = day;
    }
    if (hitDay !== null) return {status:'present', hitDay};
    return {status:covered(path, horizon) ? 'absent' : 'unknown', hitDay:null};
  }
  return {patients, horizons:raw.horizons, tasks, workloads, counts, covered, classify};
}
