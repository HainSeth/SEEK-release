// A readable view of the released tokens. Keep every token available for inspection.
// Partial diagnosis factors or lab measurements can occur at a generation boundary.
const LABS = {
  '6690-2': 'White blood cell count',
  '789-8': 'Red blood cell count',
  '718-7': 'Hemoglobin',
  '4544-3': 'Hematocrit',
  '787-2': 'Mean red cell volume',
  '785-6': 'Mean cell hemoglobin',
  '786-4': 'Mean cell hemoglobin concentration',
  '788-0': 'Red cell distribution width',
  '777-3': 'Platelet count'
};

function plain(value) {
  return value.toLowerCase().replaceAll('_', ' ');
}

function title(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function interval(value) {
  if (value.startsWith('LT')) return 'under ' + value.slice(2);
  if (value.startsWith('GE')) return value.slice(2) + ' or later';
  // The fitted tokenizer uses left-closed, right-open intervals.
  const [low, high] = value.split('-').map(Number);
  return Number.isFinite(high) ? low + '–' + (high - 1) : value;
}

function codeLabel(category, code) {
  if (category === 'medication') return 'Medication · ATC ' + code;
  const dotted = code.length > 3 ? code.slice(0, 3) + '.' + code.slice(3) : code;
  if (code === 'G43719') return 'Migraine · ' + dotted;
  if (code === 'J209') return 'Acute bronchitis · ' + dotted;
  return 'Diagnosis · ' + dotted;
}

const GAPS = {
  '1m-5m': '1–5 minutes', '5m-15m': '5–15 minutes', '15m-1h': '15–60 minutes',
  '1h-2h': '1–2 hours', '2h-6h': '2–6 hours', '6h-12h': '6–12 hours',
  '12h-1d': '12–24 hours', '1d-3d': '1–3 days', '3d-1w': '3–7 days',
  '1w-2w': '1–2 weeks', '2w-1mo': '2 weeks to 1 month', '1mo-3mo': '1–3 months'
};

function gapLabel(tokens) {
  // One largest-bucket token also represents a rounded 6–9 month gap.
  if (tokens.every(raw => raw === 'TIME//3mo-6mo')) {
    return tokens.length === 1 ? 'Time passes · 3–9 months' :
      'Time passes · about ' + (tokens.length * 6) + ' months';
  }
  if (tokens.length === 1) return 'Time passes · ' + (GAPS[tokens[0].split('//')[1]] || tokens[0]);
  return 'Time passes · ' + tokens.length + ' time tokens';
}

function singleLabel(category, token) {
  const [, value] = token.split('//');
  switch (category) {
    case 'encounter_start': return title(plain(value)) + ' visit begins';
    case 'encounter_end': return title(plain(value)) + ' visit ends';
    case 'department_specialty': return title(plain(value));
    case 'chief_complaint': return 'Presenting complaint · ' + value;
    case 'chief_complaint_body_location': return 'Complaint location · ' + plain(value);
    case 'procedure': return 'Procedure · ' + token.replace('//', ' ');
    case 'sex': return 'Sex · ' + ({F: 'female', M: 'male'}[value] || plain(value));
    case 'race': return 'Race · ' + title(plain(value));
    case 'age_start': {
      const [age, year] = value.split(',');
      if (!year) return 'Age and start year · ' + value;
      const ageText = age.startsWith('GE') ? age.slice(2) + ' or older' : interval(age);
      const yearText = year.startsWith('LT') ? 'before ' + year.slice(2) : interval(year);
      return 'Age ' + ageText + ' · first visit ' + yearText;
    }
    case 'special': return title(plain(token.slice(1, -1)));
    case 'quantile': return 'Measurement quantile · ' + token;
    default: return token;
  }
}

export function decodeEvents(ids, vocabulary) {
  const events = [];
  let pos = 0;
  while (pos < ids.length) {
    const start = pos++;
    const {token, category} = vocabulary[ids[start]];
    const tokens = [token];
    let label;
    if (category === 'time') {
      while (pos < ids.length && vocabulary[ids[pos]].category === 'time') {
        tokens.push(vocabulary[ids[pos++]].token);
      }
      label = gapLabel(tokens);
    } else if (category === 'diagnosis' || category === 'medication') {
      const [system, part, value] = token.split('//');
      if (part === '1-3') {
        let code = value;
        for (const nextPart of ['4-5', '6-7']) {
          const next = vocabulary[ids[pos]]?.token;
          if (!next?.startsWith(system + '//' + nextPart + '//')) break;
          code += next.split('//')[2];
          tokens.push(next);
          pos++;
        }
        label = codeLabel(category, code);
      } else {
        label = title(category) + ' code fragment · ' + value;
      }
    } else if (category === 'numeric_lab') {
      const code = token.split('//')[1];
      label = LABS[code] || 'Measurement · LOINC ' + code;
      const next = vocabulary[ids[pos]];
      if (next?.category === 'quantile' || next?.token === '[UNK]') {
        label += ' · ' + next.token;
        tokens.push(next.token);
        pos++;
      }
    } else {
      label = singleLabel(category, token);
    }
    events.push({label, category, tokens, start, end: pos});
  }
  return events;
}
