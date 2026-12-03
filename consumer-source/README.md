# SEEK consumer source

This code bundle supports inspection and generation from released model checkpoints and synthetic patient examples, capacity estimates based on measured pilot data, and inspection of the tokenizer, training and inference implementations. The manifest pins the selected files to this release. The dataset and weights are separate downloads. The eFabric production pipeline and historical training source are accounted for separately in the release index and scientific provenance.

Use Python 3.12 in a fresh environment. For the quickstart, install PyArrow and a compatible PyTorch and Transformers environment. The example below uses the PyTorch and Transformers versions used for the CPU fixture smoke. Select the appropriate PyTorch build for your hardware.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install 'torch==2.6.0' 'transformers==4.53.2' pyarrow safetensors
```

Obtain a model and matching small training sample at the exact revisions in the SEEK release record. Use separate local directories. Set the two manifest digests below from that record. For example, if the release index calls the components `SEEK-T` and `sample-dataset`, use the `manifest_sha256` for each respective entry. In the public source directory run:

```bash
: "${MODEL:?Set MODEL to the downloaded model directory}"
: "${SAMPLE:?Set SAMPLE to the matching patient example directory}"
: "${MODEL_SHA:?Set MODEL_SHA to the published model manifest digest}"
: "${SAMPLE_SHA:?Set SAMPLE_SHA to the published sample manifest digest}"
python -B scripts/try_seek_release.py --model "$MODEL" --sample "$SAMPLE" \
  --model-sha256 "$MODEL_SHA" --sample-sha256 "$SAMPLE_SHA" --device cpu
```

The output includes the decoded patient prefix, the observed next event token and the model continuation. The command reads local files and verifies both bundles before it opens weights. A greedy continuation illustrates model operation on simulated data.

The pilot-budget template records phase-specific storage measurements and optional model-specific timings. To project a campaign, copy `config/releases/pilot-budget.example.json` to a new file, fill the applicable fields with observed measurements, and run the example below in this source directory. The volume allocation is expressed in decimal TB. Set the target to the eligible population of interest.

```bash
PYTHONPATH=src python - <<'PY'
import json
from pathlib import Path
from seek.ingestion.release_budget import project_budget

measurements = json.loads(Path("pilot-measurements.json").read_text())
print(json.dumps(project_budget(measurements, 118_000_000, 50), indent=2))
PY
```

The tokenizer and training modules expose SEEK's algorithms and configuration. Their full pipeline uses additional dependencies from the versioned producer environment. Downstream projects can start from the aligned, cleared event and token bundles. Historical source generation used separately licensed terminology inputs.

SEEK-authored software uses Apache 2.0. Project-authored documentation and covered data use CC BY 4.0. Keep applicable notices with copies and cite the exact release. The component scope and third-party terms are in `docs/release/LICENSING.md` at the root of the download.
