// Explicitly requested fresh sampling reads the published synthetic discharge
// prefix from its upstream release. Only the verified benchmark download is cached.
const revision = 'c35602bae8b157ebc80a72067b80d502ff0927be';
const source = 'https://huggingface.co/datasets/eotles/SEEK-benchmark/resolve/' +
  revision + '/panels/shared_future/ed_discharge/future_cohort.parquet';
const byteLength = 1054097;
const sha256 = '16d48da8d07c865832b38cfe512f188efeed4496633be8d3182301a01653f028';
let verifiedFile;

async function download(signal) {
  const response = await fetch(source, {signal, credentials: 'omit'});
  if (!response.ok) throw new Error('Could not download the public discharge benchmark.');
  const file = await response.arrayBuffer();
  if (file.byteLength !== byteLength) throw new Error('Unexpected public benchmark size.');
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', file));
  const hex = Array.from(digest, x => x.toString(16).padStart(2, '0')).join('');
  if (hex !== sha256) throw new Error('Public benchmark verification failed.');
  verifiedFile = file;
  return file;
}

export async function loadForecastPrompt(patientId, {signal} = {}) {
  if (!/^ED-(0[1-9]|[12][0-9]|3[0-2])$/.test(patientId)) throw new Error('Unknown public benchmark patient.');
  signal?.throwIfAborted();
  const file = verifiedFile ?? await download(signal);
  signal?.throwIfAborted();
  // The compressed list lives in one large Parquet row group. Decode it on a
  // short-lived worker so neither decompression nor BigInt conversion blocks UI.
  const worker = new Worker(new URL('./forecast-prompt-worker.js', import.meta.url), {type: 'module'});
  let onAbort;
  try {
    return await new Promise((resolve, reject) => {
      onAbort = () => reject(signal.reason);
      signal?.addEventListener('abort', onAbort, {once: true});
      worker.onmessage = ({data}) => data.error ? reject(new Error(data.error)) : resolve(data.prompt);
      worker.onerror = () => reject(new Error('Could not read the benchmark prompt in this browser.'));
      worker.postMessage({file, order: Number(patientId.slice(3)) - 1});
    });
  } finally {
    signal?.removeEventListener('abort', onAbort);
    worker.terminate();
  }
}
