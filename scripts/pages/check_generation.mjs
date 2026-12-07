// node scripts/pages/check_generation.mjs downloads/SEEK-T/checkpoint/model.safetensors
import assert from 'node:assert/strict';
import {createHash, webcrypto} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {createPrefixScorer} from '../../docs/lab/generation-inference.js';
import {MODEL, readCheckpoint} from '../../docs/lab/inference.mjs';

// Reference from the pinned FP32 Qwen2ForCausalLM checkpoint, eager forward
// over each entire prefix, use_cache=False. Divide last-token logits by 0.8
// and take a double-precision softmax over the full vocabulary.
const reference = {
  emergency: {
    path: [17, 334, 358, 356, 660],
    next: [[373, .998565420], [660, .000329364], [2, .000079889]],
    first: [[373, .902268016], [13, .057176491], [357, .007303741]],
    third: [[239, .639885352], [334, .205557371], [245, .061799794]],
  },
  wellness: {
    path: [311, 21, 299, 24, 326],
    next: [[25, .119133628], [26, .106392010], [21, .105307730]],
    first: [[327, .931984633], [301, .036610682], [303, .009342647]],
    third: [[327, .984135543], [301, .005938424], [300, .002777038]],
  },
  ambulatory: {
    path: [17, 245, 245, 237, 265],
    next: [[7, .423159940], [249, .247051439], [242, .182969431]],
    first: [[244, .999961341], [249, .000009249], [242, .000007214]],
    third: [[6, .955951444], [298, .021950204], [244, .005848266]],
  },
  'three-visits': {
    path: [16, 239, 237, 389, 369],
    next: [[370, .999885065], [349, .000053054], [651, .000007790]],
    first: [[288, .999629374], [446, .000360062], [575, .000000956]],
    third: [[387, .999433043], [348, .000153720], [423, .000037350]],
  },
};
function verify(actual, expected) {
  assert.deepEqual(actual.map(([id]) => id), expected.map(([id]) => id));
  for (let i = 0; i < expected.length; i++) {
    const probability = expected[i][1];
    assert.ok(Math.abs(actual[i][1] - probability) < .0000002 + .00002 * probability,
      `Token ${expected[i][0]}: got ${actual[i][1]}, expected ${probability}`);
  }
}

if (!process.argv[2]) throw Error('Pass the path to the released SEEK-T model.safetensors file.');
const bytes = await readFile(process.argv[2]);
assert.equal(createHash('sha256').update(bytes).digest('hex'), MODEL.sha256);
const model = readCheckpoint(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
const score = createPrefixScorer(model);
const asset = async name => JSON.parse(await readFile(new URL('../../docs/lab/' + name, import.meta.url), 'utf8'));
const tutorial = await asset('cases.json');
const tree = await asset('generation-paths.json');
assert.equal(tutorial.model.sha256, MODEL.sha256);
assert.equal(tree.weightSha256, MODEL.sha256);
assert.equal(tree.temperature, .8);
for (const history of tutorial.cases) {
  const {path, next, first, third} = reference[history.id];
  const inputs = [...history.prompt];
  const nodes = tree.cases[history.id].nodes;
  for (let i = 0; i < path.length; i++) {
    const saved = nodes[path.slice(0, i).join('.')];
    assert.ok(saved.some(([id]) => id === path[i]), 'Prefix follows a saved, selectable branch');
    verify(score(inputs, .8), saved);
    inputs.push(path[i]);
  }
  verify(score(inputs, .8), next);
  verify(score([...inputs, next[0][0]], .8), first);
  verify(score(inputs, .8), next);  // Undo to the prefix previously scored.
  verify(score([...inputs, next[2][0]], .8), third);
  verify(score([...inputs, next[0][0]], .8), first);  // Switch a suffix of equal length.
}

// Follow the most probable alternative for 32 additional live steps.
const history = tutorial.cases.find(c => c.id === 'ambulatory');
const extended = history.prompt.concat(reference.ambulatory.path);
for (let step = 0; step < 32; step++) extended.push(score(extended, .8)[0][0]);
verify(score(extended, .8), [[17, .909288462], [13, .060594966], [16, .021049222]]);

// Repeating an input past the old 256-token ceiling exercises position encoding.
const segment = history.prompt.concat(history.observed);
const long = Array.from({length:257}, (_, i) => segment[i % segment.length]);
verify(score(long, .8), [[237, .998854965], [239, .001074156], [334, .000023668]]);

assert.throws(() => score(Array(8192).fill(17), .8), /context/);

// Exercise the shipped web-worker handler with the local-file upload route.
// A failed integrity check must allow a retry, and subsequent steps reuse the model.
const messages = [];
globalThis.self = {postMessage: message => messages.push(message)};
if (!globalThis.crypto) Object.defineProperty(globalThis, 'crypto', {value:webcrypto});
await import('../../docs/lab/generation-worker.js');
const ids = history.prompt.concat(reference.ambulatory.path);
async function requestScore(prefix, file) {
  messages.length = 0;
  await self.onmessage({data:{type:'score', ids:prefix, temperature:.8, file}});
  return messages.at(-1);
}
const damaged = new Blob([bytes.subarray(0, -1), Uint8Array.of(bytes.at(-1) ^ 1)]);
assert.match((await requestScore(ids, damaged)).message, /SHA-256/);
const recovered = await requestScore(ids, new Blob([bytes]));
assert.equal(recovered.type, 'choices');
assert.ok(messages.some(m => m.type === 'loading' && m.loaded === bytes.length));
verify(recovered.choices, reference.ambulatory.next);
const appended = await requestScore([...ids, reference.ambulatory.next[0][0]]);
verify(appended.choices, reference.ambulatory.first);
assert.deepEqual(messages.map(m => m.type), ['scoring', 'choices']);
console.log('Verified saved-to-live scores in ' + tutorial.cases.length + ' cases, undo, alternative branches, 32 successive live predictions, a 257-token context and checkpoint integrity recovery.');
