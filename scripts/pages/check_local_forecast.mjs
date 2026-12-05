// Run with the release SEEK-T model.safetensors file. This exercise uses an
// independent new sample from the tutorial's synthetic training history.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash, webcrypto} from 'node:crypto';
import {MODEL, readCheckpoint} from '../../docs/lab/inference.mjs';
import {sampleLocalForecasts, summarizeLocalDraw} from '../../docs/lab/forecast-local-sampling.js';
if (!globalThis.crypto) globalThis.crypto = webcrypto;
const raw = JSON.parse(await readFile(new URL('../../docs/lab/cases.json', import.meta.url)));
const vocab = raw.vocabulary;
const index = new Map(vocab.map(({token}, id) => [token, id]));
const tokens = (...parts) => parts.map(part => {
  assert.ok(index.has(part), part);
  return index.get(part);
});
const inspect = (...parts) => summarizeLocalDraw(tokens(...parts), vocab);
const atBoundary = inspect('LOINC//4548-4', 'TIME//1mo-3mo', ...Array(6).fill('TIME//3d-1w'),
  'ENCOUNTER_START//EMERGENCY', 'ICD10CM//1-3//J32', 'ICD10CM//4-5//9',
  'ATC//1-3//N02', 'ATC//4-5//BE', 'ATC//6-7//01', 'TIME//1m-5m');
assert.deepEqual(atBoundary.trace.events, [
  {start:8, end:8, key:'ed'}, {start:9, end:10, key:'sinusitis'}, {start:11, end:13, key:'medication'},
]);
assert.deepEqual(atBoundary.summary.events, [[90,'ed'], [90,'sinusitis'], [90,'medication']]);
assert.equal(atBoundary.summary.status, 'horizon');
assert.equal(atBoundary.summary.coverageDays, 90);
const terminal = inspect('TIME//2w-1mo','[DEATH]').summary;
assert.equal(terminal.coverageDays, 90);
assert.equal(terminal.clockDays, 22);
assert.equal(terminal.status, 'death');
assert.equal(inspect('TIME//2w-1mo','[PATIENT_SEPARATOR]').summary.coverageDays, 22);
assert.equal(inspect('TIME//3mo-6mo').summary.clockDays, 135);
assert.equal(inspect('TIME//2w-1mo','[TIMELINE_END]').summary.status, 'timeline_end');
assert.equal(inspect(...Array(512).fill('Q7')).summary.status, 'token_cap');
assert.throws(() => inspect('Q7'), /Incomplete/);
assert.throws(() => inspect('[TIMELINE_END]','Q7'), /beyond/);
if (!process.argv[2]) throw new Error('Pass the path to the released SEEK-T model.safetensors.');
const bytes = await readFile(process.argv[2]);
assert.equal(createHash('sha256').update(bytes).digest('hex'), MODEL.sha256);
const model = readCheckpoint(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
const {prompt} = raw.cases.find(c => c.id === 'emergency');
const result = sampleLocalForecasts(model, prompt, vocab, () => {});
assert.ok(result.seed >= 0x40000000 && result.seed <= 0x7fffffff);
assert.equal(result.draws.length, 32);
assert.equal(result.summaries.length, 32);
for (const [i, draw] of result.draws.entries()) {
  const {trace, summary} = summarizeLocalDraw(draw.tokenIds, vocab);
  assert.deepEqual(trace, draw);
  assert.deepEqual(summary, result.summaries[i]);
}
console.log('Checked outcome spans, time boundaries, all four stop conditions and 32 new browser-sampled continuations.');
