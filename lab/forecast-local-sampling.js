import {createDecoder, MODEL_CONTEXT, sample, seededRandom} from './inference.mjs';

const DAY = 86400;
const HORIZON = 90;
const DRAWS = 32;
const MAX_NEW = 512;

// Midpoints in seconds of SEEK_TIME_BUCKETS, in their released order. A
// single long bucket represents 135 days and immediately crosses this horizon.
const durations = new Map([
  ['1m-5m',180], ['5m-15m',600], ['15m-1h',2250], ['1h-2h',5400],
  ['2h-6h',14400], ['6h-12h',32400], ['12h-1d',64800],
  ['1d-3d',2*DAY], ['3d-1w',5*DAY], ['1w-2w',10.5*DAY], ['2w-1mo',22*DAY],
  ['1mo-3mo',60*DAY], ['3mo-6mo',135*DAY],
]);
const stops = new Map([
  ['[DEATH]', 'death'], ['[PATIENT_SEPARATOR]', 'patient_boundary'], ['[TIMELINE_END]', 'timeline_end'],
]);
const direct = new Map([
  ['ENCOUNTER_START//EMERGENCY','ed'], ['ENCOUNTER_START//INPATIENT','inpatient'],
  ['ENCOUNTER_START//AMBULATORY','ambulatory'], ['ENCOUNTER_START//OUTPATIENT','ambulatory'],
  ['ENCOUNTER_START//WELLNESS','ambulatory'], ['ENCOUNTER_START//URGENT_CARE','urgent'],
  ['LOINC//718-7','hemoglobin'], ['LOINC//4548-4','a1c'],
]);

function eventSpans(tokens, seconds) {
  const events = [];
  for (let start = 0; start < tokens.length; start++) {
    if (seconds[start] === 0 || seconds[start] > HORIZON * DAY) continue;
    const token = tokens[start];
    let key = direct.get(token);
    let end = start;
    if (token === 'ICD10CM//1-3//J32' && tokens[start + 1] === 'ICD10CM//4-5//9' &&
        !tokens[start + 2]?.startsWith('ICD10CM//6-7//')) {
      key = 'sinusitis';
      end++;
    } else if (/^ATC\/\/1-3\/\/[A-Z]\d{2}$/.test(token) &&
               /^ATC\/\/4-5\/\/[A-Z]{2}$/.test(tokens[start + 1]) &&
               /^ATC\/\/6-7\/\/\d{2}$/.test(tokens[start + 2])) {
      key = 'medication';
      end += 2;
    }
    if (key) events.push({start, end, key});
  }
  return events;
}

function days(seconds) { return Number((seconds / DAY).toFixed(9)); }

export function summarizeLocalDraw(tokenIds, vocabulary) {
  if (!Array.isArray(tokenIds) || !tokenIds.length || tokenIds.length > MAX_NEW ||
      tokenIds.some(id => !Number.isInteger(id) || !vocabulary[id]?.token)) {
    throw new Error('The forecast contains an invalid token sequence.');
  }
  const elapsedSeconds = [];
  let seconds = 0, status = 'token_cap';
  const tokens = tokenIds.map(id => vocabulary[id].token);
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i];
    if (token.startsWith('TIME//')) {
      const duration = durations.get(token.slice(6));
      if (!Number.isFinite(duration)) throw new Error('Unexpected time bucket in the tokenizer.');
      seconds += duration;
    }
    elapsedSeconds.push(seconds);
    const stop = seconds > HORIZON * DAY ? 'horizon' : stops.get(token);
    if (stop) {
      if (i !== tokens.length - 1) throw new Error('The sampled sequence extends beyond its stopping point.');
      status = stop;
    }
  }
  if (status === 'token_cap' && tokenIds.length !== MAX_NEW) throw new Error('Incomplete forecast continuation.');
  const events = eventSpans(tokens, elapsedSeconds);
  const trace = {tokenIds, elapsedSeconds, events};
  const summary = {
    tokens:tokenIds.length, clockDays:days(seconds), status,
    coverageDays:status === 'death' || status === 'horizon' ? HORIZON : days(seconds),
    events:events.map(({start, key}) => [days(elapsedSeconds[start]), key]),
  };
  return {trace, summary};
}

export function sampleLocalForecasts(model, prompt, vocabulary, onProgress) {
  if (!Array.isArray(prompt) || !prompt.length || prompt.length > 1024 ||
      vocabulary.length !== 1207 || vocabulary[prompt.at(-1)]?.token !== 'ENCOUNTER_END//EMERGENCY') {
    throw new Error('An ED-discharge model input and its released tokenizer are required.');
  }
  const forward = createDecoder(model, MODEL_CONTEXT);
  let initial;
  onProgress({phase:'prefill', loaded:0, total:prompt.length});
  for (let i = 0; i < prompt.length; i++) {
    initial = forward(prompt[i], i + 1 === prompt.length);
    if ((i + 1) % 32 === 0) onProgress({phase:'prefill', loaded:i + 1, total:prompt.length});
  }
  const seed = (crypto.getRandomValues(new Uint32Array(1))[0] & 0x3fffffff) + 0x40000000;
  const draws = [], summaries = [];
  const secondsById = vocabulary.map(({token}) => {
    if (!token.startsWith('TIME//')) return 0;
    const seconds = durations.get(token.slice(6));
    if (!Number.isFinite(seconds)) throw new Error('Unexpected time bucket in the tokenizer.');
    return seconds;
  });
  for (let draw = 0; draw < DRAWS; draw++) {
    forward.rewind(prompt.length);
    const random = seededRandom(seed + draw);
    const ids = [];
    let seconds = 0;
    let logits = initial;
    onProgress({phase:'generating', draw, draws:DRAWS, tokens:0});
    while (ids.length < MAX_NEW) {
      const id = sample(logits, 1, random);
      ids.push(id);
      seconds += secondsById[id];
      if (seconds > HORIZON * DAY || stops.has(vocabulary[id].token) || ids.length === MAX_NEW) break;
      logits = forward(id);
      if (ids.length % 32 === 0) onProgress({phase:'generating', draw, draws:DRAWS, tokens:ids.length});
    }
    const {trace, summary} = summarizeLocalDraw(ids, vocabulary);
    draws.push(trace);
    summaries.push(summary);
  }
  return {seed, draws, summaries};
}
