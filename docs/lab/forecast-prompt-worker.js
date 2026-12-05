import {readParquetRows} from './vendor/forecast-parquet.js';

self.onmessage = async ({data: {file, order}}) => {
  try {
    // The pinned panel's physical rows follow selection_order. Verify the
    // match and the ED discharge boundary before handing a prefix to SEEK-T.
    const [row] = await readParquetRows(file, ['selection_order', 'prompt_token_ids', 'prompt_token_count'], order, order + 1);
    if (!row || Number(row.selection_order) !== order || row.prompt_token_ids?.length !== Number(row.prompt_token_count)) {
      throw new Error('The public discharge prefix does not match the selected row.');
    }
    const prompt = row.prompt_token_ids.slice(-1024).map(Number);
    if (!prompt.every(id => Number.isInteger(id) && id >= 0 && id < 1207) || prompt.at(-1) !== 333) {
      throw new Error('Invalid token sequence for the public SEEK-T discharge prompt.');
    }
    self.postMessage({prompt});
  } catch (error) {
    self.postMessage({error: error.message || 'Failed to read the public discharge prefix.'});
  }
};
