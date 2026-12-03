#!/usr/bin/env bash

set -Eeuo pipefail

# Diagnostic repeated-exposure training for SEEK model sizes on the existing
# frozen training stream. This starts training only. It does not attach the
# rollout-heavy evaluation pipeline.

SEEK_ROOT="${SEEK_ROOT:-${HOME}/seek}"
MODEL=""
EXPOSURE=""
RUN_NAME=""
FORWARD_ARGS=()

usage() {
  cat <<'EOF'
Usage: run_efabric_seek_repeated_exposure_job.sh --model seek-m|seek-l --exposure N [options]

Options:
  --run-name NAME    Override canonical run name.
  remaining options are forwarded to run_efabric_scaling_training_job.sh

Canonical run name:
  <model>-repeat-<N>x-8192-v1

N must be an integer >= 2. The learning-rate schedule is planned to the complete
requested exposure horizon from the beginning. This is a fixed-unique-data
training-budget diagnostic, not unique-data scaling.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="${2:?--model requires seek-m or seek-l}"
      shift 2
      ;;
    --exposure)
      EXPOSURE="${2:?--exposure requires an integer >= 2}"
      shift 2
      ;;
    --run-name)
      RUN_NAME="${2:?--run-name requires a value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

case "${MODEL}" in
  seek-m|seek-l) ;;
  *)
    echo "Error: --model must be seek-m or seek-l." >&2
    usage >&2
    exit 2
    ;;
esac

if [[ ! "${EXPOSURE}" =~ ^[0-9]+$ ]] || (( EXPOSURE < 2 )); then
  echo "Error: --exposure must be an integer >= 2." >&2
  usage >&2
  exit 2
fi

if [[ -z "${RUN_NAME}" ]]; then
  RUN_NAME="${MODEL}-repeat-${EXPOSURE}x-8192-v1"
fi

STREAM_MANIFEST="${SEEK_ROOT}/data/cache/training/streams/full/stream_manifest.json"
if [[ ! -f "${STREAM_MANIFEST}" ]]; then
  echo "Error: training stream manifest missing: ${STREAM_MANIFEST}" >&2
  exit 1
fi
if [[ ! -f "${SEEK_ROOT}/scripts/run_efabric_scaling_training_job.sh" ]]; then
  echo "Error: canonical scaling training launcher missing under ${SEEK_ROOT}" >&2
  exit 1
fi

ONE_PASS_TOKENS="$(python3 - "${STREAM_MANIFEST}" <<'PY'
import json
import sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
context = 8192
stream_tokens = int(manifest["splits"]["train"]["stream_token_count"])
full_windows = (stream_tokens - 1) // context
if full_windows <= 0:
    raise SystemExit("training stream has no complete 8192-token windows")
print(full_windows * context)
PY
)"
PLANNED_TOTAL_TOKENS="$(( ONE_PASS_TOKENS * EXPOSURE ))"

echo "=== SEEK REPEATED-EXPOSURE DIAGNOSTIC ==="
echo "model:                 ${MODEL}"
echo "run:                   ${RUN_NAME}"
echo "unique stream tokens:  ${ONE_PASS_TOKENS}"
echo "total exposure:        ${EXPOSURE}x"
echo "total tokens consumed: ${PLANNED_TOTAL_TOKENS}"
echo "evaluation policy:     training only; evaluate held-out loss separately"

echo
exec bash "${SEEK_ROOT}/scripts/run_efabric_scaling_training_job.sh" \
  --model "${MODEL}" \
  --run-name "${RUN_NAME}" \
  --planned-total-tokens "${PLANNED_TOTAL_TOKENS}" \
  "${FORWARD_ARGS[@]}"
