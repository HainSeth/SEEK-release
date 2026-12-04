// Run from any directory: node scripts/pages/check_tutorial.mjs downloads/SEEK-T/checkpoint/model.safetensors
// The saved reference trajectories are produced independently by Hugging Face Transformers.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {decodeEvents} from '../../docs/lab/decode.js';
import {createDecoder, generate, MODEL, readCheckpoint} from '../../docs/lab/inference.mjs';

if (!process.argv[2]) throw new Error('Pass the path to the released SEEK-T model.safetensors file.');
const checkpoint = await readFile(process.argv[2]);
assert.equal(checkpoint.length, MODEL.bytes);
assert.equal(createHash('sha256').update(checkpoint).digest('hex'), MODEL.sha256);
const model = readCheckpoint(checkpoint.buffer.slice(checkpoint.byteOffset, checkpoint.byteOffset + checkpoint.byteLength));
const data = JSON.parse(await readFile(new URL('../../docs/lab/cases.json', import.meta.url), 'utf8'));
assert.equal(data.model.revision, MODEL.revision);
assert.equal(data.model.sha256, MODEL.sha256);
// Factor tokens have meaning only within the matching system and code group.
// Keep fragments visible if a continuation starts or ends inside a code.
const tokenIds = new Map(data.vocabulary.map((entry, index) => [entry.token, index]));
const decode = (...tokens) => decodeEvents(tokens.map(token => tokenIds.get(token)), data.vocabulary);
const [migraine] = decode('ICD10CM//1-3//G43', 'ICD10CM//4-5//71', 'ICD10CM//6-7//9');
assert.match(migraine.label, /migraine/i);
assert.equal(migraine.detail, 'ICD-10-CM G43.719');
const [acetaminophen] = decode('ATC//1-3//N02', 'ATC//4-5//BE', 'ATC//6-7//01');
assert.match(acetaminophen.label, /acetaminophen/i);
const [partialDrug, orphanDiagnosis] = decode('ATC//1-3//N02', 'ICD10CM//4-5//71');
assert.equal(partialDrug.label, 'Partial medication code');
assert.equal(orphanDiagnosis.label, 'Diagnosis code fragment');
const [hematocrit] = decode('LOINC//4544-3', 'Q7');
assert.match(hematocrit.label, /hematocrit.*bin 7/i);

let paths = 0;
let tokens = 0;
for (const example of data.cases) {
  const reference = example.nextToken;
  const forward = createDecoder(model);
  let logits;
  for (const id of example.prompt) logits = forward(id);
  const maximum = Math.max(...logits);
  const weights = Float64Array.from(logits, x => Math.exp((x - maximum) / reference.temperature));
  const total = weights.reduce((a, b) => a + b, 0);
  const ranked = Array.from(weights.keys()).sort((a, b) => weights[b] - weights[a]);
  assert.deepEqual(ranked.slice(0, 3), reference.top.map(x => x.id));
  let remaining = 1;
  for (const entry of reference.top) {
    const chance = weights[entry.id] / total;
    assert.ok(Math.abs(chance - entry.probability) < 0.00001);
    remaining -= chance;
  }
  assert.ok(Math.abs(remaining - reference.remainingProbability) < 0.00001);
  for (const replay of example.replays) {
    const ids = Array.from(generate(model, {
      prompt: example.prompt, seed: replay.seed, temperature: replay.temperature, maxTokens: 32
    }));
    assert.deepEqual(ids, replay.ids, example.id + ', seed ' + replay.seed);
    paths++;
    tokens += ids.length;
  }
}
console.log('Matched ' + tokens + ' reference tokens across ' + paths + ' SEEK-T trajectories.');
console.log('Matched top-three first-token probabilities for all ' + data.cases.length + ' histories.');
