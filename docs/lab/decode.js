import { diagnosisNames, diagnosisGroupNames, medicationNames } from './clinical-codes.js';
import { labNames, complaintNames, procedureNames } from './clinical-terms.js';

const gaps = {
  '1m-5m': '1–5 minutes', '5m-15m': '5–15 minutes', '15m-1h': '15–60 minutes',
  '1h-2h': '1–2 hours', '2h-6h': '2–6 hours', '6h-12h': '6–12 hours',
  '12h-1d': '12–24 hours', '1d-3d': '1–3 days', '3d-1w': '3–7 days',
  '1w-2w': '1–2 weeks', '2w-1mo': '2 weeks to 1 month', '1mo-3mo': '1–3 months',
};

const special = {
  '[TIMELINE_START]': 'Patient timeline begins', '[TIMELINE_END]': 'Patient timeline ends',
  '[PATIENT_SEPARATOR]': 'Boundary between patient records', '[DEATH]': 'Death recorded',
  '[PAD]': 'Padding token', '[UNK]': 'Unrecognized or unavailable value',
};

function plain(value) {
  return value.toLowerCase().replaceAll('_', ' ');
}

function title(value) {
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function interval(value) {
  if (value.startsWith('LT')) return 'under ' + value.slice(2);
  if (value.startsWith('GE')) return value.slice(2) + ' or later';
  const [low, high] = value.split('-').map(Number);
  return Number.isFinite(high) ? low + '–' + (high - 1) : value;
}

function ageAndYear(value) {
  const [age, year] = value.split(',');
  if (!year) return 'Age and first-visit year outside fitted groups';
  const ageText = age.startsWith('GE') ? age.slice(2) + ' or older' : interval(age);
  const yearText = year.startsWith('LT') ? 'before ' + year.slice(2) : interval(year);
  return `Age ${ageText} at first visit, ${yearText}`;
}

function gapLabel(tokens) {
  if (tokens.every(token => token === 'TIME//3mo-6mo')) {
    // A single terminal bucket can represent a rounded longer gap. Repeated
    // terminal buckets encode the nearest number of 180-day periods.
    if (tokens.length === 1) return '3–9 months pass';
    const months = tokens.length * 6;
    return months >= 24 ? `About ${months / 12} years pass` : `About ${months} months pass`;
  }
  if (tokens.length === 1) return `${gaps[tokens[0].split('//')[1]]} pass`;
  return `Time advances across ${tokens.length} interval tokens`;
}

function coded(category, code) {
  if (category === 'diagnosis') {
    const dotted = code.length > 3 ? code.slice(0, 3) + '.' + code.slice(3) : code;
    const detail = `ICD-10-CM ${dotted}`;
    if (diagnosisNames[code]) return { label: diagnosisNames[code], detail };
    if (diagnosisGroupNames[code]) return { label: `${diagnosisGroupNames[code]} (diagnosis group)`, detail };
    return { label: 'Unresolved diagnosis code', detail };
  }
  const detail = `ATC ${code}`;
  if (medicationNames[code]) return { label: medicationNames[code], detail };
  return { label: code.length < 7 ? 'Partial medication code' : 'Unresolved medication code', detail };
}

function describeEntry({ token, category }) {
  const [, value, fragment] = token.split('//');
  switch (category) {
    case 'time': return { label: value === '3mo-6mo' ? 'Long time-gap token' : `Time gap of ${gaps[value]}`, detail: '' };
    case 'encounter_start': return { label: `${title(plain(value))} visit begins`, detail: '' };
    case 'encounter_end': return { label: `${title(plain(value))} visit ends`, detail: '' };
    case 'department_specialty': return { label: `Specialty · ${plain(value)}`, detail: '' };
    case 'chief_complaint': return { label: complaintNames[value] || 'Visit reason without a matched name', detail: `Visit reason · SNOMED CT ${value}` };
    case 'chief_complaint_body_location': return { label: `Symptom location · ${plain(value)}`, detail: '' };
    case 'procedure': return { label: procedureNames[value] || 'Procedure without a matched name', detail: `Procedure · CPT ${value}` };
    case 'numeric_lab': return { label: labNames[value] || 'Measurement without a matched name', detail: `Measurement · LOINC ${value}` };
    case 'sex': return { label: `Sex recorded as ${{ F: 'female', M: 'male' }[value] || plain(value)}`, detail: '' };
    case 'race': return { label: `Race recorded as ${title(plain(value))}`, detail: '' };
    case 'age_start': return { label: ageAndYear(value), detail: '' };
    case 'special': return { label: special[token] || 'Record marker', detail: '' };
    case 'quantile': return { label: `Measurement result in bin ${token.slice(1)}`, detail: 'Ordered result bin for this measurement' };
    case 'diagnosis':
    case 'medication': {
      if (value === '1-3') return coded(category, fragment);
      const system = category === 'diagnosis' ? 'ICD-10-CM' : 'ATC';
      return { label: `${title(category)} code fragment`, detail: `${system} characters ${value.replace('-', '–')} · ${fragment}` };
    }
    default: return { label: 'Unrecognized event token', detail: token };
  }
}

// Describe an individual draw without inferring later tokens. A value fragment
// can acquire a more specific meaning once the complete event is available.
export function describeToken(id, vocabulary) {
  const entry = vocabulary[id];
  return { ...describeEntry(entry), category: entry.category, token: entry.token };
}

export function decodeEvents(ids, vocabulary) {
  const events = [];
  let pos = 0;
  while (pos < ids.length) {
    const start = pos++;
    const entry = vocabulary[ids[start]];
    const { token, category } = entry;
    const tokens = [token];
    let description = describeEntry(entry);
    if (category === 'time') {
      while (pos < ids.length && vocabulary[ids[pos]].category === 'time') tokens.push(vocabulary[ids[pos++]].token);
      description = { label: gapLabel(tokens), detail: '' };
    } else if (category === 'diagnosis' || category === 'medication') {
      const [system, part, prefix] = token.split('//');
      if (part === '1-3') {
        let code = prefix;
        for (const nextPart of ['4-5', '6-7']) {
          const next = vocabulary[ids[pos]]?.token;
          if (!next?.startsWith(`${system}//${nextPart}//`)) break;
          code += next.split('//')[2];
          tokens.push(next);
          pos++;
        }
        description = coded(category, code);
      }
    } else if (category === 'numeric_lab') {
      const next = vocabulary[ids[pos]];
      if (next?.category === 'quantile' || next?.token === '[UNK]') {
        const result = next.category === 'quantile' ? `result bin ${next.token.slice(1)}` : 'result unavailable';
        description = { ...description, label: `${description.label} · ${result}` };
        tokens.push(next.token);
        pos++;
      }
    }
    events.push({ ...description, category, tokens, start, end: pos });
  }
  return events;
}
