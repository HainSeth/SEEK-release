// Coordinates are fitted once on the release. Cosines use the original 256 dimensions.
export async function loadEmbeddingSpace(release, onChange) {
  const metadataUrl = new URL('./token-embeddings.json', import.meta.url);
  const response = await fetch(metadataUrl);
  if (!response.ok) throw new Error('Embedding coordinates unavailable');
  const atlas = await response.json();
  const { pc1, dimensions, rowCount, vectors } = atlas;
  if (atlas.format !== 'seek-token-embeddings/1' || atlas.model?.sha256 !== release.model.sha256 ||
      atlas.model.revision !== release.model.revision || rowCount !== release.vocabulary.length ||
      dimensions !== 256 || !Array.isArray(pc1?.scores) || pc1.scores.length !== rowCount ||
      !pc1.scores.every(Number.isFinite) || !(pc1.min < pc1.max) ||
      !(pc1.explainedVarianceRatio > 0 && pc1.explainedVarianceRatio <= 1) ||
      vectors?.dtype !== 'float32-le' || vectors.shape[0] !== rowCount ||
      vectors.shape[1] !== dimensions || vectors.bytes !== rowCount * dimensions * 4)
    throw new Error('Embedding metadata does not match the release');
  let matrix;
  const space = {
    dimensions, scores: pc1.scores, min: pc1.min, max: pc1.max,
    variance: pc1.explainedVarianceRatio, vectorState: 'loading',
    cosine(a, b) {
      if (!matrix || !Number.isInteger(a) || !Number.isInteger(b) ||
          a < 0 || b < 0 || a >= rowCount || b >= rowCount) return null;
      if (a === b) return 1;
      let dot = 0;
      for (let i = 0; i < dimensions; i++) dot += matrix[a * dimensions + i] * matrix[b * dimensions + i];
      return Math.max(-1, Math.min(1, dot));
    },
  };
  onChange(space);
  try {
    const blob = await fetch(new URL(vectors.file, metadataUrl));
    if (!blob.ok) throw new Error('Embedding vectors unavailable');
    const buffer = await blob.arrayBuffer();
    if (buffer.byteLength !== vectors.bytes) throw new Error('Incorrect embedding vector count');
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', buffer));
    const hex = Array.from(digest, value => value.toString(16).padStart(2, '0')).join('');
    if (hex !== vectors.sha256) throw new Error('Embedding vector checksum mismatch');
    const littleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
    const view = new DataView(buffer);
    matrix = littleEndian ? new Float32Array(buffer) :
      Float32Array.from({length: rowCount * dimensions}, (_, i) => view.getFloat32(i * 4, true));
    space.vectorState = 'ready';
  } catch {
    space.vectorState = 'unavailable';
  }
  onChange(space);
  return space;
}

// Study only positions shared by both continuations after the common prefix.
export function compareAlignedTokens(left, right, geometry) {
  const count = Math.min(left.length, right.length);
  let firstDifference = 0;
  while (firstDifference < count && left[firstDifference] === right[firstDifference]) firstDifference++;
  let firstMatch = null, nearest = null;
  for (let i = firstDifference; i < count; i++) {
    if (left[i] === right[i]) {
      firstMatch ??= i;
    } else if (geometry?.vectorState === 'ready') {
      const score = geometry.cosine(left[i], right[i]);
      if (score !== null && (!nearest || score > nearest.score)) nearest = {index: i, score};
    }
  }
  return {firstMatch, nearest};
}
