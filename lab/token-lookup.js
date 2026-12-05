// Exact token/ID identity and contextual decoding for the released v0.0.0 tokenizer.
import { decodeEvents, describeToken } from './decode.js';
import { diagnosisNames, diagnosisGroupNames, medicationNames } from './clinical-codes.js';

// The fitted measurements have both float32 and float64 boundaries. For a
// float32 boundary, show the shortest number of significant digits that reads
// back to the same float32. The numeric properties retain the exact bounds.
function displayNumber(value) {
  if (Math.fround(value) !== value) return String(value);
  for (let precision = 1; precision <= 9; precision++) {
    const decimal = Number(value.toPrecision(precision));
    if (Math.fround(decimal) === value) return String(decimal);
  }
  return String(value);
}

function formatRange(lower, upper, unit, format) {
  const suffix = unit ? ' ' + unit : '';
  if (lower === null && upper === null) return 'All finite values' + suffix;
  if (lower === null) return '≤ ' + format(upper) + suffix;
  if (upper === null) return '> ' + format(lower) + suffix;
  return '(' + format(lower) + ', ' + format(upper) + ']' + suffix;
}

function expandGroups(groups) {
  return groups.map(({ key, unit, trainCount, trainUniqueValues, boundaries, tokens }) => ({
    key, unit, trainCount, trainUniqueValues,
    bins: tokens.map((token, index) => {
      const lower = index ? boundaries[index - 1] : null;
      const upper = index < boundaries.length ? boundaries[index] : null;
      return {
        token, lower, upper, lowerInclusive: false, upperInclusive: upper !== null,
        label: formatRange(lower, upper, unit, displayNumber),
        exactLabel: formatRange(lower, upper, unit, String),
      };
    }),
  }));
}

function describeCohortCode([family, code, ids], vocabulary) {
  const compact = code.replaceAll('.', '');
  const system = family === 'ICD10CM' ? 'ICD-10-CM' : 'ATC';
  const name = family === 'ICD10CM'
    ? diagnosisNames[compact] || diagnosisGroupNames[compact]
    : medicationNames[compact];
  return {
    code, system, ids, label: name || 'Name unavailable',
    fullyRepresentable: ids.every(id => vocabulary[id].token !== '[UNK]'),
  };
}

function describeLookupRow(id, vocabulary) {
  const row = describeToken(id, vocabulary);
  const { token, category } = row;
  if (category === 'diagnosis' || category === 'medication') {
    const [, position, piece] = token.split('//');
    const system = category === 'diagnosis' ? 'ICD-10-CM' : 'ATC';
    const prefix = position === '1-3';
    const name = prefix && category === 'diagnosis'
      ? diagnosisNames[piece] || diagnosisGroupNames[piece] : null;
    const kind = prefix ? 'prefix' : 'code piece';
    row.label = `${system} ${kind} ${piece}${name ? ' · ' + name : ''}`;
    row.detail = `${system} characters ${position.replace('-', '–')}. ` +
      (prefix ? 'This token starts a code.' : 'This token extends a preceding code prefix.');
  } else if (category === 'quantile') {
    row.label = `Measurement result bin ${token}`;
    row.detail = 'Pair this token with its measurement to see ranges fitted for each unit. Some measurements use fewer than ten bins.';
  } else if (category === 'time' && token === 'TIME//3mo-6mo') {
    row.label = 'Long time gap · 90 to under 270 days as a single token';
    row.detail = 'For gaps of at least 180 days the tokenizer emits one token per rounded 180-day period.';
  } else if (category === 'age_start') {
    if (token.endsWith('//UNSEEN_TRAIN')) {
      row.label = 'Unseen combination of age and first-visit year';
      row.detail = 'Fallback when the joint age and year category was absent from training.';
    } else {
      row.detail = 'Joint category for age in completed years and calendar year at the first encounter.';
    }
  }
  return row;
}

function normalize(query) {
  return String(query ?? '').trim().toLowerCase();
}

function searchCode(text) {
  return normalize(text).replace(/^(?:icd-?10-?cm|atc)(?:\/\/|\s+)/, '').replaceAll('.', '');
}

export function createTokenLookup(vocabulary, artifact) {
  if (artifact?.schemaVersion !== 1 || artifact.rows?.length !== vocabulary.length) {
    throw new Error('The reverse lookup and tutorial vocabulary are incompatible.');
  }

  const rows = artifact.rows.map(([token, category, trainCount, isPredefined], id) => {
    if (vocabulary[id].token !== token || vocabulary[id].category !== category) {
      throw new Error('Tokenizer mismatch at ID ' + id + '.');
    }
    const retained = artifact.retained[id];
    return {
      id, ...describeLookupRow(id, vocabulary), trainCount, isPredefined,
      retainedRank: retained?.[0] ?? null, retainedTrainCount: retained?.[1] ?? null,
      ageCoverage: artifact.ageCoverage[id] ?? null,
    };
  });
  const index = new Map(rows.map(row => [row.token, row]));
  if (index.size !== rows.length) throw new Error('The vocabulary has duplicate token strings.');
  const categories = [...new Set(rows.map(row => row.category))].sort();
  const labs = new Map(Object.entries(artifact.labGroups).map(([key, groups]) => [key, expandGroups(groups)]));
  const cohortCodes = artifact.cohortCodes.map(entry => describeCohortCode(entry, vocabulary));
  const indexedCodes = new Map();
  for (const code of cohortCodes) {
    for (const id of new Set(code.ids)) {
      // The out-of-vocabulary marker represents any missing input. It has no
      // intrinsic association with a particular clinical concept.
      if (rows[id].token === '[UNK]') continue;
      if (!indexedCodes.has(id)) indexedCodes.set(id, []);
      indexedCodes.get(id).push(code);
    }
  }

  function byId(value) {
    if (typeof value === 'string') {
      if (!/^\d+$/.test(value.trim())) return null;
      value = Number(value.trim());
    }
    return Number.isSafeInteger(value) && value >= 0 ? rows[value] ?? null : null;
  }

  function byToken(token) {
    return index.get(token) ?? null;
  }

  function findCodes(query) {
    const q = normalize(query);
    if (!q) return cohortCodes.slice();
    const compact = searchCode(q);
    return cohortCodes.filter(({ code, label }) =>
      (compact && searchCode(code).includes(compact)) || normalize(label).includes(q)
    );
  }

  function search(query = '', category = 'all') {
    const q = normalize(query);
    const inCategory = row => category === 'all' || row.category === category;
    if (!q) return rows.filter(inCategory);
    const idMatch = q.match(/^(?:id\s*[:#]?\s*|#)(\d+)$/);
    if (idMatch) {
      const row = byId(idMatch[1]);
      return row && inCategory(row) ? [row] : [];
    }
    const compact = searchCode(q);
    const matched = new Set(cohortCodes
      .filter(({ code, label }) => searchCode(code) === compact ||
        (q.length > 2 && normalize(label).includes(q)))
      .flatMap(code => code.ids)
      .filter(id => rows[id].token !== '[UNK]')
    );
    const direct = byId(q) ?? byToken(String(query).trim());
    const results = rows.filter(row => inCategory(row) && (
      matched.has(row.id) || normalize(row.token).includes(q) || normalize(row.label).includes(q) ||
      normalize(row.detail).includes(q) || normalize(row.category.replaceAll('_', ' ')).includes(q)
    ));
    if (direct && inCategory(direct)) return [direct, ...results.filter(row => row !== direct)];
    return results;
  }

  function measurementBins(loincTokenOrCode) {
    const token = String(loincTokenOrCode);
    return labs.get(token.startsWith('LOINC//') ? token : 'LOINC//' + token) ?? [];
  }

  function binForValue(loincTokenOrCode, unit, value) {
    if (!Number.isFinite(value)) return null;
    const group = measurementBins(loincTokenOrCode).find(g => g.unit === unit);
    return group?.bins.find(bin =>
      (bin.lower === null || value > bin.lower) && (bin.upper === null || value <= bin.upper)
    ) ?? null;
  }

  function decode(ids) {
    for (const id of ids) {
      if (!Number.isSafeInteger(id) || !byId(id)) throw new RangeError('Unknown token ID: ' + id);
    }
    return decodeEvents(ids, vocabulary).map(event => {
      const item = { ...event, ids: ids.slice(event.start, event.end), measurementRanges: [], measurementNote: '' };
      if (event.category !== 'numeric_lab' || event.tokens.length < 2) return item;
      const groups = measurementBins(event.tokens[0]);
      const q = event.tokens[1];
      for (const group of groups) {
        const bin = group.bins.find(bin => bin.token === q);
        if (bin) item.measurementRanges.push({ unit: group.unit, ...bin });
      }
      if (q === '[UNK]') item.measurementNote = 'The tokenizer could not assign a fitted result bin.';
      else if (!item.measurementRanges.length) item.measurementNote = 'This result bin was not fitted for this measurement.';
      else if (groups.length > 1) item.measurementNote = 'The token sequence omits the unit. Ranges are listed for fitted units that use this bin.';
      else item.measurementNote = 'Interval fitted on the training data. The token specifies a range of possible values.';
      return item;
    });
  }

  function encode(tokens) {
    return tokens.map(token => {
      const row = byToken(token);
      if (!row) throw new RangeError('Unknown fitted token: ' + token);
      return row.id;
    });
  }

  return {
    rows, categories, source: artifact.source, tokenizerVersion: artifact.tokenizerVersion,
    byId, byToken, findCodes, search, measurementBins, binForValue, decode, encode,
    codesForToken(id) { return indexedCodes.get(byId(id)?.id) ?? []; },
  };
}
