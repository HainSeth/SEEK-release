// Each invocation creates a fresh, independently seeded research sample in a
// disposable worker. Only the caller associates the result with a patient.
export function replayForecasts({patientId, prompt, vocabulary, checkpointFile, signal, onProgress}) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new DOMException('Forecast cancelled.', 'AbortError'));
    const worker = new Worker(new URL('./forecast-replay-worker.js', import.meta.url), {type:'module'});
    function finish(result, error) {
      worker.terminate();
      signal?.removeEventListener('abort', cancel);
      if (error) reject(error);
      else resolve(result);
    }
    const cancel = () => finish(null, new DOMException('Forecast cancelled.', 'AbortError'));
    signal?.addEventListener('abort', cancel, {once:true});
    worker.onmessage = ({data}) => {
      if (data.type === 'progress') onProgress?.(data);
      else if (data.type === 'complete') finish({...data.result, patientId});
      else if (data.type === 'error') finish(null, new Error(data.message));
    };
    worker.onerror = () => finish(null, new Error('The local forecast worker stopped. Try again.'));
    worker.onmessageerror = worker.onerror;
    try {
      worker.postMessage({prompt, vocabulary, checkpointFile});
    } catch (error) {
      finish(null, error);
    }
  });
}
