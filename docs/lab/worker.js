import {MODEL, generate} from './inference.mjs';

import {loadCheckpoint} from './checkpoint-loader.js';

let checkpoint;
let running = false;


self.onmessage = async ({data}) => {
  if (data.type !== 'generate' || running) return;
  running = true;
  try {
    if (!checkpoint) {
      self.postMessage({type: 'loading', loaded: 0, total: MODEL.bytes});
      checkpoint = await loadCheckpoint((loaded, total) => self.postMessage({type:'loading', loaded, total}));
    }
    self.postMessage({type: 'prefill'});
    for (const id of generate(checkpoint, data)) self.postMessage({type: 'token', id});
    self.postMessage({type: 'done'});
  } catch (error) {
    self.postMessage({type: 'error', message: error.message});
  } finally {
    running = false;
  }
};
