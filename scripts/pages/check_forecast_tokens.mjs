// Audit the shipped heatmap data without installing the model or its dependencies.
// Run with node scripts/pages/check_forecast_tokens.mjs [--trace-dir PATH] [--strict].
import assert from 'node:assert/strict';
import {access, readFile} from 'node:fs/promises';
import {basename, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import {prepareForecasts} from '../../docs/lab/forecast-analytics.js';
import {loadForecastTokens} from '../../docs/lab/forecast-tokens.js';

const readJson = async url => JSON.parse(await readFile(url, 'utf8'));
const lab = new URL('../../docs/lab/', import.meta.url);
const {values} = parseArgs({options: {'trace-dir': {type: 'string'}, strict: {type: 'boolean'}}});
const directory = values['trace-dir'] ?? fileURLToPath(new URL('forecast-tokens/', lab));
globalThis.fetch = async url => ({ok: true, json: () => readJson(join(directory, basename(fileURLToPath(url))))});
const raw = await readJson(new URL('forecast-samples.json', lab));
const {vocabulary} = await readJson(new URL('cases.json', lab));
const {classify} = prepareForecasts(raw);
const day = 86400;
const maxDay = Math.max(...raw.horizons);
const maxSeconds = maxDay * day;
const roundDays = seconds => Number((seconds / day).toFixed(9));
const units = {m: 60, h: 3600, d: day, w: 7 * day, mo: 30 * day};
const singleCodes = new Map(raw.outcomes.flatMap(task => task.codes.map(code => [code, task.id])));
const terminals = new Map([['[DEATH]', 'death'], ['[TIMELINE_END]', 'timeline_end'], ['[PATIENT_SEPARATOR]', 'patient_boundary']]);

function seconds(text) {
  const [, count, unit] = /^(\d+)(mo|w|d|h|m)$/.exec(text);
  return Number(count) * units[unit];
}

// Release time buckets are explicit ranges. A run consisting only of the
// largest bucket uses 0.75 of its upper bound for a singleton, or n upper
// bounds for a repeated run (see IncrementalFutureSemanticMatcher).
function clockFor(tokens) {
  const stamps = [];
  let committed = 0;
  let gaps = [];
  for (const token of tokens) {
    if (token.startsWith('TIME//')) {
      gaps.push(token.slice(6));
      const value = gaps.every(gap => gap === '3mo-6mo')
        ? (gaps.length === 1 ? 0.75 : gaps.length) * seconds('6mo')
        : gaps.reduce((sum, gap) => {
            const [low, high] = gap.split('-');
            return sum + (seconds(low) + seconds(high)) / 2;
          }, 0);
      stamps.push(committed + value);
    } else {
      committed = stamps.at(-1) ?? 0;
      gaps = [];
      stamps.push(committed);
    }
  }
  return stamps;
}

function outcomesFor(tokens, stamps) {
  const events = [];
  for (let start = 0; start < tokens.length; start++) {
    if (stamps[start] <= 0 || stamps[start] > maxSeconds) continue;
    let end = start;
    let code = tokens[start];
    const first = /^(ICD10CM|ATC)\/\/1-3\/\/(.+)$/.exec(code);
    if (first) {
      const [, system, prefix] = first;
      let value = prefix;
      for (const part of ['4-5', '6-7']) {
        const next = tokens[end + 1];
        const header = system + '//' + part + '//';
        if (!next?.startsWith(header)) break;
        value += next.slice(header.length);
        end++;
      }
      if (system === 'ICD10CM' && value.length > 3) value = value.slice(0, 3) + '.' + value.slice(3);
      code = system + '//' + value;
    }
    const key = /^ATC\/\/[A-Z]\d{2}[A-Z]{2}\d{2}$/.test(code) ? 'medication' : singleCodes.get(code);
    if (key) events.push({start, end, key});
  }
  return events;
}

let paths = 0, tokenCount = 0, eventCount = 0;
for (const patient of raw.patients) {
  if (patient.id === 'ED-04' && !values.strict) {
    try {
      await access(join(directory, patient.id + '.json'));
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
      console.log('ED-04 uses the archived summary. No precomputed token file was supplied.');
      continue;
    }
  }
  const detail = await loadForecastTokens(patient.id);
  assert.equal(detail.draws.length, patient.draws.length);
  for (const [j, trace] of detail.draws.entries()) {
    const archived = patient.draws[j];
    const tokens = trace.tokenIds.map(id => vocabulary[id].token);
    const stamps = clockFor(tokens);
    assert.equal(tokens.length, archived.tokens);
    assert.deepEqual(trace.elapsedSeconds, stamps);
    const events = outcomesFor(tokens, stamps);
    assert.deepEqual(trace.events, events);
    assert.deepEqual(events.map(({start, key}) => [roundDays(stamps[start]), key]), archived.events);
    assert.ok(tokens.slice(0, -1).every((t, i) => !terminals.has(t) && stamps[i] <= maxSeconds));
    const last = stamps.at(-1);
    const stop = terminals.get(tokens.at(-1)) ?? (last > maxSeconds ? 'horizon' : 'token_cap');
    if (stop === 'token_cap') assert.equal(tokens.length, 512);
    const coverage = stop === 'death' || stop === 'horizon' ? maxSeconds : last;
    assert.equal(archived.status, stop);
    assert.equal(archived.clockDays, roundDays(last));
    assert.equal(archived.coverageDays, roundDays(coverage));
    for (const h of raw.horizons) {
      for (const {id} of raw.outcomes) {
        const hit = events.find(e => e.key === id && stamps[e.start] <= h * day);
        assert.deepEqual(classify(archived, id, h), {
          status: hit ? 'present' : coverage >= h * day ? 'absent' : 'unknown',
          hitDay: hit ? roundDays(stamps[hit.start]) : null,
        });
      }
    }
    paths++;
    eventCount += events.length;
    tokenCount += tokens.length;
  }
}
console.log(`Verified ${tokenCount} generated tokens, ${eventCount} outcome spans, all ${paths} stop reasons and all four horizons.`);
