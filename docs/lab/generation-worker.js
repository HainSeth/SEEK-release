import { MODEL } from './inference.mjs';
import { loadCheckpoint } from './checkpoint-loader.js';
import { createPrefixScorer } from './generation-inference.js';

let scorer;
let running = false;
self.onmessage = async ({data}) => {
  if (data.type !== 'score' || running) return;
  running = true;
  try {
    if (!scorer) {
      self.postMessage({type:'loading', loaded:0, total:MODEL.bytes});
      const model = await loadCheckpoint((loaded, total) => self.postMessage({type:'loading', loaded, total}), data.file);
      scorer = createPrefixScorer(model);
    }
    self.postMessage({type:'scoring'});
    self.postMessage({type:'choices', choices:scorer(data.ids, data.temperature)});
  } catch (error) {
    self.postMessage({type:'error', message:error.message || 'Could not score this sequence.'});
  } finally {
    running = false;
  }
};
