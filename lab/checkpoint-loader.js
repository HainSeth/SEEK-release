import {MODEL, readCheckpoint} from './inference.mjs';

export async function loadCheckpoint(onProgress, file) {
  const response = file ? new Response(file) : await fetch(MODEL.url, {credentials: 'omit', referrerPolicy: 'no-referrer'});
  if (!response.ok) throw new Error('Could not download SEEK-T (HTTP ' + response.status + ').');
  const bytes = new Uint8Array(MODEL.bytes);
  const reader = response.body.getReader();
  let received = 0;
  let lastProgress = 0;
  for (;;) {
    const {value, done} = await reader.read();
    if (done) break;
    if (received + value.length > bytes.length) throw new Error('Unexpected checkpoint size.');
    bytes.set(value, received);
    received += value.length;
    if (received - lastProgress >= 262144 || received === bytes.length) {
      onProgress(received, bytes.length);
      lastProgress = received;
    }
  }
  if (received !== bytes.length) throw new Error('Incomplete checkpoint download. Please retry.');
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const hex = Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join('');
  if (hex !== MODEL.sha256) throw new Error('The downloaded checkpoint failed its SHA-256 check.');
  return readCheckpoint(bytes.buffer);
}
