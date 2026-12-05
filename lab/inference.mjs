// Small FP32 CPU decoder for the released SEEK-T Qwen2 checkpoint.
// The worker downloads the original safetensors file and verifies its SHA-256 first.
export const MODEL = Object.freeze({
  name: 'SEEK-T',
  revision: 'd5e67b579b183d9dfe422e2ab265de6890014d84',
  url: 'https://huggingface.co/eotles/SEEK-T/resolve/d5e67b579b183d9dfe422e2ab265de6890014d84/checkpoint/model.safetensors',
  bytes: 26441464,
  sha256: '6a69f024fd10fe2f411ed7dab51edbd854dd302dda170cc3de808970362ecdc5'
});

// From checkpoint/config.json at MODEL.revision.
const width = 256;
const heads = 4;
const headWidth = width / heads;
const intermediate = 1024;
const depth = 6;
const vocab = 1207;
const headScale = 1 / Math.sqrt(headWidth);
export const END_TOKEN = 3;
export const DEMO_CONTEXT = 256;
export const MODEL_CONTEXT = 8192;

export function readCheckpoint(buffer) {
  const headerBytes = Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerBytes)));
  const dataStart = 8 + headerBytes;
  function weight(name, size) {
    const info = header[name];
    if (!info || info.dtype !== 'F32' || info.data_offsets[1] - info.data_offsets[0] !== size * 4) {
      throw new Error('Unexpected SEEK-T tensor: ' + name);
    }
    return new Float32Array(buffer, dataStart + info.data_offsets[0], size);
  }
  const layers = Array.from({length: depth}, (_, index) => {
    const base = 'model.layers.' + index + '.';
    const get = (name, size) => weight(base + name, size);
    return {
      inputNorm: get('input_layernorm.weight', width),
      postNorm: get('post_attention_layernorm.weight', width),
      query: get('self_attn.q_proj.weight', width * width),
      queryBias: get('self_attn.q_proj.bias', width),
      key: get('self_attn.k_proj.weight', width * width),
      keyBias: get('self_attn.k_proj.bias', width),
      value: get('self_attn.v_proj.weight', width * width),
      valueBias: get('self_attn.v_proj.bias', width),
      output: get('self_attn.o_proj.weight', width * width),
      gate: get('mlp.gate_proj.weight', intermediate * width),
      up: get('mlp.up_proj.weight', intermediate * width),
      down: get('mlp.down_proj.weight', intermediate * width)
    };
  });
  return {
    layers,
    embedding: weight('model.embed_tokens.weight', vocab * width),
    norm: weight('model.norm.weight', width)
  };
}

function linear(matrix, input, bias = null) {
  const columns = input.length;
  const output = new Float32Array(matrix.length / columns);
  for (let row = 0, offset = 0; row < output.length; row++, offset += columns) {
    let sum = bias ? bias[row] : 0;
    for (let j = 0; j < columns; j++) sum += matrix[offset + j] * input[j];
    output[row] = sum;
  }
  return output;
}

function rmsNorm(values, gain) {
  let squares = 0;
  for (let i = 0; i < values.length; i++) squares += values[i] * values[i];
  const scale = 1 / Math.sqrt(squares / values.length + 1e-6);
  return values.map((x, i) => x * scale * gain[i]);
}

function rotateHeads(vector, cos, sin) {
  for (let h = 0; h < heads; h++) {
    const start = h * headWidth;
    for (let i = 0; i < headWidth / 2; i++) {
      const a = start + i;
      const b = a + headWidth / 2;
      const first = vector[a];
      vector[a] = first * cos[i] - vector[b] * sin[i];
      vector[b] = vector[b] * cos[i] + first * sin[i];
    }
  }
}

function attention(query, keys, values) {
  const attended = new Float32Array(width);
  const scores = new Float64Array(keys.length);
  for (let h = 0; h < heads; h++) {
    const start = h * headWidth;
    let maximum = -Infinity;
    for (let t = 0; t < keys.length; t++) {
      let dot = 0;
      for (let i = start; i < start + headWidth; i++) dot += query[i] * keys[t][i];
      scores[t] = dot * headScale;
      maximum = Math.max(maximum, scores[t]);
    }
    let total = 0;
    for (let t = 0; t < keys.length; t++) total += scores[t] = Math.exp(scores[t] - maximum);
    for (let t = 0; t < keys.length; t++) {
      const chance = scores[t] / total;
      for (let i = start; i < start + headWidth; i++) attended[i] += chance * values[t][i];
    }
  }
  return attended;
}

// A separate decoder state per continuation prevents cache sharing across patients.
export function createDecoder(model, context = DEMO_CONTEXT) {
  if (!Number.isInteger(context) || context < 1 || context > MODEL_CONTEXT) throw new Error('Invalid context length.');
  const cache = model.layers.map(() => ({keys: [], values: []}));
  let position = 0;
  function forward(id, readLogits = true) {
    if (!Number.isInteger(id) || id < 0 || id >= vocab) throw new Error('Invalid SEEK token ID.');
    if (position >= context) throw new Error('The decoder reached its context limit of ' + context + ' tokens.');
    const angles = Array.from({length: headWidth / 2}, (_, i) => position * 10000 ** (-2 * i / headWidth));
    const cos = angles.map(Math.cos);
    const sin = angles.map(Math.sin);
    position++;
    // Each token begins with a copy. In-place residuals must never mutate the checkpoint.
    const hidden = model.embedding.slice(id * width, (id + 1) * width);
    model.layers.forEach((layer, index) => {
      const input = rmsNorm(hidden, layer.inputNorm);
      const query = linear(layer.query, input, layer.queryBias);
      const key = linear(layer.key, input, layer.keyBias);
      const value = linear(layer.value, input, layer.valueBias);
      rotateHeads(query, cos, sin);
      rotateHeads(key, cos, sin);
      const {keys, values} = cache[index];
      keys.push(key);
      values.push(value);
      const projected = linear(layer.output, attention(query, keys, values));
      for (let i = 0; i < width; i++) hidden[i] += projected[i];
      const mlpInput = rmsNorm(hidden, layer.postNorm);
      const gate = linear(layer.gate, mlpInput);
      const up = linear(layer.up, mlpInput);
      for (let i = 0; i < intermediate; i++) up[i] *= gate[i] / (1 + Math.exp(-gate[i]));
      const mlpOutput = linear(layer.down, up);
      for (let i = 0; i < width; i++) hidden[i] += mlpOutput[i];
    });
    if (readLogits) return linear(model.embedding, rmsNorm(hidden, model.norm));
  }
  forward.rewind = length => {
    if (!Number.isInteger(length) || length < 0 || length > position) throw new Error('Invalid cache position.');
    for (const layer of cache) {
      layer.keys.length = length;
      layer.values.length = length;
    }
    position = length;
  };
  return forward;
}

// Mulberry32 supplies deterministic draws for the teaching UI, with no external state.
export function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let x = Math.imul(state ^ (state >>> 15), state | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

export function sample(logits, temperature, random) {
  let best = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
  if (temperature === 0) return best;
  const weights = Float64Array.from(logits, logit => Math.exp((logit - logits[best]) / temperature));
  const mass = weights.reduce((a, b) => a + b, 0);
  let threshold = random() * mass;
  for (let i = 0; i < weights.length; i++) {
    threshold -= weights[i];
    if (threshold < 0) return i;
  }
  return best;
}

export function* generate(model, {prompt, seed, temperature, maxTokens}) {
  if (!Array.isArray(prompt) || !prompt.length || !Number.isInteger(maxTokens) ||
      maxTokens < 1 || prompt.length + maxTokens > DEMO_CONTEXT) throw new Error('Invalid generation length.');
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xFFFFFFFF) throw new Error('Use an unsigned 32-bit seed.');
  if (!Number.isFinite(temperature) || temperature < 0 || temperature > 5) throw new Error('Invalid sampling temperature.');
  const random = seededRandom(seed);
  const forward = createDecoder(model);
  let logits;
  for (let i = 0; i < prompt.length; i++) logits = forward(prompt[i], i === prompt.length - 1);
  for (let i = 0; i < maxTokens; i++) {
    const id = sample(logits, temperature, random);
    yield id;
    if (id === END_TOKEN || i + 1 === maxTokens) break;
    logits = forward(id);
  }
}
