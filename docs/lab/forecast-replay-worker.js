import {loadCheckpoint} from './checkpoint-loader.js';
import {sampleLocalForecasts} from './forecast-local-sampling.js';

self.onmessage = async ({data}) => {
  const progress = state => self.postMessage({type:'progress', ...state});
  try {
    const model = await loadCheckpoint((loaded, total) => progress({phase:'loading', loaded, total}), data.checkpointFile);
    const result = sampleLocalForecasts(model, data.prompt, data.vocabulary, progress);
    self.postMessage({type:'complete', result});
  } catch (error) {
    self.postMessage({type:'error', message:error.message || 'The local forecast failed.'});
  }
};
