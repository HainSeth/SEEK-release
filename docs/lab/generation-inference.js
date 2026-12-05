import { createDecoder, MODEL_CONTEXT } from './inference.mjs';

// Cache the active prefix. After a fork, discard only KV rows at and after
// the changed token. A shorter prefix needs its own final logits.
export function createPrefixScorer(model) {
  const forward = createDecoder(model, MODEL_CONTEXT);
  let prefix = [];
  let logits;
  return function score(ids, temperature) {
    if (!Array.isArray(ids) || ids.length === 0 || ids.length >= MODEL_CONTEXT ||
        ids.some(id => !Number.isInteger(id) || id < 0 || id >= 1207)) {
      throw new Error('The next token must fit within the 8,192-token model context.');
    }
    if (!Number.isFinite(temperature) || temperature <= 0) throw new Error('Invalid sampling temperature.');
    let same = 0;
    while (same < ids.length && same < prefix.length && ids[same] === prefix[same]) same++;
    if (same !== ids.length || same !== prefix.length) {
      const keep = Math.min(same, ids.length - 1);
      forward.rewind(keep);
      for (let i = keep; i < ids.length; i++) logits = forward(ids[i], i === ids.length - 1);
      prefix = ids.slice();
    }
    const top = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, 3);
    const peak = logits[top[0]];
    const weights = Float64Array.from(logits, value => Math.exp((value - peak) / temperature));
    const total = weights.reduce((a, b) => a + b, 0);
    return top.map(id => [id, weights[id] / total]);
  };
}
