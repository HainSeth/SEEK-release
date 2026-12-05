// Node 22+; pass the pinned public future_cohort.parquet. Add --pyarrow to
// compare the exact returned IDs with a separate Python/PyArrow read.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFile} from 'node:fs/promises';
import {Worker as Thread} from 'node:worker_threads';
import {parseArgs} from 'node:util';
import {loadForecastPrompt} from '../../docs/lab/forecast-prompt.js';

const {values, positionals} = parseArgs({options: {pyarrow: {type: 'boolean'}}, allowPositionals: true});
if (positionals.length !== 1) throw new Error('Pass the pinned public ED discharge cohort parquet file.');
const file = await readFile(positionals[0]);
const samples = JSON.parse(await readFile(new URL('../../docs/lab/forecast-samples.json', import.meta.url)));
const original = file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
let bytes = original.slice(0, -1);
let downloads = 0;
globalThis.fetch = async (url, {credentials}) => {
  assert.equal(new URL(url).host, 'huggingface.co');
  assert.equal(credentials, 'omit');
  downloads++;
  return new Response(bytes);
};

// Exercise the actual browser worker module in its own thread.
const bootstrap = new URL('data:text/javascript,' + encodeURIComponent(`
  import {parentPort, workerData} from 'node:worker_threads';
  globalThis.self = globalThis;
  self.postMessage = data => parentPort.postMessage(data);
  await import(workerData);
  parentPort.on('message', data => self.onmessage({data}));
`));
let started = 0, terminated = 0;
let onStart;
globalThis.Worker = class {
  constructor(url, {type}) {
    assert.equal(type, 'module');
    this.thread = new Thread(bootstrap, {workerData: url.href});
    this.thread.on('message', data => this.onmessage({data}));
    this.thread.on('error', error => this.onerror(error));
    started++;
    if (onStart) queueMicrotask(onStart);
  }
  postMessage(data) { this.thread.postMessage(data); }
  terminate() { terminated++; this.thread.terminate(); }
};

assert.equal(downloads, 0);
await assert.rejects(loadForecastPrompt('ED-00'), /Unknown/);
await assert.rejects(loadForecastPrompt('ED-01', {signal: AbortSignal.abort()}), {name: 'AbortError'});
assert.equal(downloads, 0);
await assert.rejects(loadForecastPrompt('ED-01'), /size/);
bytes = original.slice(0);
new Uint8Array(bytes)[0] ^= 1;
await assert.rejects(loadForecastPrompt('ED-01'), /verification/);
assert.equal(started, 0);
bytes = original;
const patients = ['ED-01', 'ED-25']; // Exercise an uncropped prompt and a longer, cropped history.
for (const id of patients) {
  const prompt = await loadForecastPrompt(id);
  assert.equal(prompt.length, samples.patients.find(p => p.id === id).inputTokens);
  assert.equal(prompt.at(-1), 333);
  if (values.pyarrow) {
    const code = `
import json, sys, pyarrow.parquet as pq
i = int(sys.argv[2]) - 1
rows = pq.read_table(sys.argv[1], columns=['selection_order', 'prompt_token_ids'])
assert rows['selection_order'][i].as_py() == i
print(json.dumps(rows['prompt_token_ids'][i].as_py()[-1024:]))
`;
    const reference = execFileSync('python3', ['-c', code, positionals[0], id.slice(3)], {encoding: 'utf8'});
    assert.ok(JSON.stringify(prompt) === JSON.stringify(JSON.parse(reference)), 'PyArrow prompt mismatch');
  }
}
const controller = new AbortController();
onStart = () => controller.abort();
await assert.rejects(loadForecastPrompt('ED-01', {signal: controller.signal}), {name: 'AbortError'});
assert.equal(downloads, 3);
assert.equal(started, 3);
assert.equal(terminated, started);
console.log('Verified the official benchmark digest, selected prompt lengths, truncation, lazy loading, caching and cancellation.' +
  (values.pyarrow ? ' Both full prompts also matched PyArrow.' : ''));
