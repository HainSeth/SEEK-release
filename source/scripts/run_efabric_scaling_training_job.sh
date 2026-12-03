#!/usr/bin/env bash

set -Eeuo pipefail

# Start or resume one canonical SEEK scaling training run on EFabric.
#
# The public scaling contract is token-exposure based. The underlying trainer
# still schedules optimizer updates in steps, so this wrapper deterministically
# converts planned token exposure and the 1/8 exposure grid into absolute step
# boundaries. Each boundary is promoted to an immutable milestone and training
# immediately resumes toward the next boundary.

SEEK_ROOT="${SEEK_ROOT:-${HOME}/seek}"
GPU_BOOTSTRAP_URL="${AI_RESEARCH_ENV_GPU_BOOTSTRAP_URL:-https://raw.githubusercontent.com/eotles/ai-research-env/main/scripts/bootstrap-efabric-gpu.sh}"
GPU_ENV_NAME="${AI_RESEARCH_ENV_GPU_ENV_NAME:-ai-research-env-gpu}"
# EFabric Jobs may inject MAMBA_ROOT_PREFIX=/opt/conda, which is read-only.
# Ignore that ambient value unless an explicit SEEK/ai-research-env override is set.
MAMBA_ROOT_PREFIX="${AI_RESEARCH_ENV_MAMBA_ROOT_PREFIX:-${HOME}/.micromamba}"
export MAMBA_ROOT_PREFIX
GPU_PYTHON="${MAMBA_ROOT_PREFIX}/envs/${GPU_ENV_NAME}/bin/python"

# bootstrap-efabric-gpu.sh runs in a child shell, so environment exports made by
# that script do not propagate back here. Pin the Transformers backend in the
# Job wrapper itself before launching the canonical Python interpreter.
export USE_TORCH=1
export USE_TF=0
export USE_FLAX=0

MODEL=""
RUN_NAME=""
PLANNED_TOTAL_TOKENS=""
SIZE="full"
PROFILE="gpu-24gb"
DEVICE="cuda"
MIXED_PRECISION="bf16"
CONTEXT_LENGTH="8192"
MICRO_BATCH_SIZE="1"
GRADIENT_ACCUMULATION_STEPS="8"
CHECKPOINT_EVERY_STEPS="250"
EVALUATE_EVERY_STEPS="250"
PERIODIC_TUNING_BATCHES="2"
NO_BOOTSTRAP=false

usage() {
  cat <<'EOF'
Usage: run_efabric_scaling_training_job.sh \
  --model MODEL \
  --run-name NAME \
  [options]

Required:
  --model MODEL                  SEEK model profile: seek-t/seek-s/seek-m/seek-l
  --run-name NAME                Persistent run name under models/foundation/

Canonical scaling options:
  --planned-total-tokens N       Immutable target training exposure. When omitted,
                                 use one complete packed training-stream pass.
  --gradient-accumulation-steps N
                                 Canonical default: 8

Operational options:
  --size SIZE                    Dataset size (default: full)
  --profile PROFILE              Runtime profile (default: gpu-24gb)
  --device DEVICE                Training device (default: cuda)
  --mixed-precision MODE         bf16/fp16/no/auto (default: bf16)
  --checkpoint-every-steps N     Extra resumability checkpoint cadence (default: 250)
  --evaluate-every-steps N       Periodic tuning cadence (default: 250)
  --periodic-tuning-batches N    Fixed tuning sample size (default: 2)
  --no-bootstrap                 Skip ai-research-env reconciliation
  -h, --help                     Show this help

Scientific checkpoint policy:
  1/8  FAST
  2/8  FULL
  3/8  FAST
  4/8  FULL
  5/8  FAST
  6/8  FULL
  7/8  FAST
  8/8  FULL

Behavior:
  * planned_total_tokens is the scaling experiment's primary exposure variable.
  * The same command starts a missing run or resumes an interrupted run.
  * An interruption before the first resumable checkpoint is restarted safely
    from the canonical seed on resubmission.
  * Each 1/8 exposure boundary is published under milestones/ with READY metadata.
  * Published scientific milestones are retained independently of rolling
    operational checkpoints.
  * Training never waits for evaluation.
  * An already-complete, fully-published run exits successfully.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="${2:?--model requires a value}"
      shift 2
      ;;
    --run-name)
      RUN_NAME="${2:?--run-name requires a value}"
      shift 2
      ;;
    --planned-total-tokens)
      PLANNED_TOTAL_TOKENS="${2:?--planned-total-tokens requires a value}"
      shift 2
      ;;
    --size)
      SIZE="${2:?--size requires a value}"
      shift 2
      ;;
    --profile)
      PROFILE="${2:?--profile requires a value}"
      shift 2
      ;;
    --device)
      DEVICE="${2:?--device requires a value}"
      shift 2
      ;;
    --mixed-precision)
      MIXED_PRECISION="${2:?--mixed-precision requires a value}"
      shift 2
      ;;
    --checkpoint-every-steps)
      CHECKPOINT_EVERY_STEPS="${2:?--checkpoint-every-steps requires a value}"
      shift 2
      ;;
    --evaluate-every-steps)
      EVALUATE_EVERY_STEPS="${2:?--evaluate-every-steps requires a value}"
      shift 2
      ;;
    --periodic-tuning-batches)
      PERIODIC_TUNING_BATCHES="${2:?--periodic-tuning-batches requires a value}"
      shift 2
      ;;
    --gradient-accumulation-steps)
      GRADIENT_ACCUMULATION_STEPS="${2:?--gradient-accumulation-steps requires a value}"
      shift 2
      ;;
    --no-bootstrap)
      NO_BOOTSTRAP=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${MODEL}" || -z "${RUN_NAME}" ]]; then
  echo "Error: --model and --run-name are required." >&2
  usage >&2
  exit 2
fi

for value in "${CONTEXT_LENGTH}" "${MICRO_BATCH_SIZE}" "${GRADIENT_ACCUMULATION_STEPS}" "${CHECKPOINT_EVERY_STEPS}" "${EVALUATE_EVERY_STEPS}" "${PERIODIC_TUNING_BATCHES}"; do
  if ! [[ "${value}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: expected a positive integer, found: ${value}" >&2
    exit 2
  fi
done
if [[ -n "${PLANNED_TOTAL_TOKENS}" ]] && ! [[ "${PLANNED_TOTAL_TOKENS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: --planned-total-tokens must be a positive integer." >&2
  exit 2
fi

if [[ ! -d "${SEEK_ROOT}" ]]; then
  echo "Error: SEEK checkout not found: ${SEEK_ROOT}" >&2
  exit 1
fi

if [[ "${NO_BOOTSTRAP}" != true ]]; then
  echo "=== RECONCILING AI RESEARCH GPU ENVIRONMENT ==="
  bash <(curl -fsSL "${GPU_BOOTSTRAP_URL}") --no-shell
fi

if [[ ! -x "${GPU_PYTHON}" ]]; then
  echo "Error: canonical GPU Python not found: ${GPU_PYTHON}" >&2
  exit 1
fi

cd "${SEEK_ROOT}"

STREAM_MANIFEST="data/cache/training/streams/${SIZE}/stream_manifest.json"
if [[ ! -f "${STREAM_MANIFEST}" ]]; then
  echo "Error: prepared training stream is missing: ${SEEK_ROOT}/${STREAM_MANIFEST}" >&2
  exit 1
fi
if [[ ! -f "scripts/publish_scaling_checkpoint.py" ]]; then
  echo "Error: scaling checkpoint publisher is missing. Pull the latest SEEK branch." >&2
  exit 1
fi

mapfile -t PLAN_LINES < <(
  "${GPU_PYTHON}" - \
    "${STREAM_MANIFEST}" \
    "${PLANNED_TOTAL_TOKENS}" \
    "${CONTEXT_LENGTH}" \
    "${MICRO_BATCH_SIZE}" \
    "${GRADIENT_ACCUMULATION_STEPS}" <<'PY'
import json
import math
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
requested_tokens = sys.argv[2].strip()
context = int(sys.argv[3])
micro_batch = int(sys.argv[4])
grad_accum = int(sys.argv[5])

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
stream_tokens = int(manifest["splits"]["train"]["stream_token_count"])
full_windows = (stream_tokens - 1) // context
if full_windows <= 0:
    raise SystemExit("Training stream has no complete context windows")

tokens_per_epoch = full_windows * context
windows_per_update = micro_batch * grad_accum
updates_per_epoch = math.ceil(full_windows / windows_per_update)
planned_tokens = int(requested_tokens) if requested_tokens else tokens_per_epoch
if planned_tokens <= 0:
    raise SystemExit("planned_total_tokens must be positive")

def steps_for_tokens(target_tokens: int) -> int:
    full_epochs, remainder = divmod(target_tokens, tokens_per_epoch)
    steps = full_epochs * updates_per_epoch
    if remainder:
        windows_needed = math.ceil(remainder / context)
        steps += math.ceil(windows_needed / windows_per_update)
    return steps

planned_steps = steps_for_tokens(planned_tokens)
print(planned_tokens)
print(planned_steps)
print(tokens_per_epoch)
for index in range(1, 9):
    target_tokens = math.ceil(planned_tokens * index / 8)
    target_step = steps_for_tokens(target_tokens)
    tier = "full" if index % 2 == 0 else "fast"
    print(f"{index}|{index / 8:.3f}|{tier}|{target_tokens}|{target_step}")
PY
)

PLANNED_TOTAL_TOKENS="${PLAN_LINES[0]}"
PLANNED_TOTAL_STEPS="${PLAN_LINES[1]}"
TOKENS_PER_STREAM_PASS="${PLAN_LINES[2]}"
TARGET_SPECS=("${PLAN_LINES[@]:3}")

RUN_ROOT="models/foundation/${RUN_NAME}"
RUN_MANIFEST="${RUN_ROOT}/run_manifest.json"
REPORT_ROOT="reports/training/${RUN_NAME}"

# A process killed before its first checkpoint leaves provenance/report files but
# no optimizer state. There is nothing resumable in that case. Re-running from
# the same canonical seed is the only valid recovery, so remove only this
# pre-checkpoint residue. Never do this once any checkpoint or milestone exists.
if [[ -d "${RUN_ROOT}" ]]; then
  shopt -s nullglob
  EXISTING_CHECKPOINTS=("${RUN_ROOT}"/checkpoints/step_*)
  EXISTING_MILESTONES=("${RUN_ROOT}"/milestones/step_*)
  shopt -u nullglob
  if (( ${#EXISTING_CHECKPOINTS[@]} == 0 && ${#EXISTING_MILESTONES[@]} == 0 )); then
    echo "Found an incomplete pre-checkpoint run with no resumable optimizer state."
    echo "Restarting ${RUN_NAME} from the canonical seed."
    rm -rf "${RUN_ROOT}" "${REPORT_ROOT}"
  elif [[ ! -f "${RUN_MANIFEST}" ]]; then
    echo "Error: run artifacts exist but run_manifest.json is missing: ${RUN_ROOT}" >&2
    echo "Refusing automatic recovery because checkpoints or milestones already exist." >&2
    exit 1
  fi
fi

if [[ -f "${RUN_MANIFEST}" ]]; then
  "${GPU_PYTHON}" - "${RUN_MANIFEST}" "${PLANNED_TOTAL_STEPS}" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
requested_steps = int(sys.argv[2])
existing = manifest.get("planned_total_steps")
if existing is not None and int(existing) != requested_steps:
    raise SystemExit(
        f"Existing run planned_total_steps={existing} does not match the "
        f"token-derived schedule horizon {requested_steps}"
    )
PY
fi

SCALING_PLAN="${RUN_ROOT}/scaling_plan.json"
if [[ -f "${SCALING_PLAN}" ]]; then
  "${GPU_PYTHON}" - "${SCALING_PLAN}" "${PLANNED_TOTAL_TOKENS}" "${PLANNED_TOTAL_STEPS}" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if int(plan.get("planned_total_tokens", -1)) != int(sys.argv[2]):
    raise SystemExit("Existing scaling plan has a different planned_total_tokens")
if int(plan.get("planned_total_steps", -1)) != int(sys.argv[3]):
    raise SystemExit("Existing scaling plan has a different derived step horizon")
PY
fi

echo "=== SEEK EFABRIC SCALING TRAINING JOB ==="
echo "SEEK root:              ${SEEK_ROOT}"
echo "Model:                  ${MODEL}"
echo "Run:                    ${RUN_NAME}"
echo "Planned total tokens:   ${PLANNED_TOTAL_TOKENS}"
echo "One stream pass tokens: ${TOKENS_PER_STREAM_PASS}"
echo "Derived total steps:    ${PLANNED_TOTAL_STEPS}"
echo "Context length:         ${CONTEXT_LENGTH}"
echo "Micro batch:            ${MICRO_BATCH_SIZE}"
echo "Gradient accumulation:  ${GRADIENT_ACCUMULATION_STEPS}"
echo "Profile:                ${PROFILE}"
echo "Scientific checkpoints: 1/8 exposure; FAST/FULL alternating"
echo "Operational checkpoint: every ${CHECKPOINT_EVERY_STEPS} steps"
echo "Periodic tuning:        every ${EVALUATE_EVERY_STEPS} steps, ${PERIODIC_TUNING_BATCHES} batches"
echo "GPU Python:             ${GPU_PYTHON}"

for spec in "${TARGET_SPECS[@]}"; do
  IFS='|' read -r TARGET_INDEX TARGET_FRACTION EVAL_TIER TARGET_TOKENS TARGET_STEP <<<"${spec}"
  MILESTONE="${RUN_ROOT}/milestones/step_$(printf '%08d' "${TARGET_STEP}")"
  READY_MARKER="${MILESTONE}/scaling_checkpoint.json"

  if [[ -f "${READY_MARKER}" ]]; then
    echo "Exposure ${TARGET_INDEX}/8 already READY: ${MILESTONE}"
    continue
  fi

  CURRENT_STEP=0
  if [[ -f "${RUN_MANIFEST}" ]]; then
    CURRENT_STEP="$(${GPU_PYTHON} - "${RUN_MANIFEST}" <<'PY'
import json
import sys
from pathlib import Path
value = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(int(value.get("global_steps") or 0))
PY
)"
  fi

  CHECKPOINT="${RUN_ROOT}/checkpoints/step_$(printf '%08d' "${TARGET_STEP}")"
  if (( CURRENT_STEP < TARGET_STEP )); then
    RESUME_ARGS=()
    if [[ -f "${RUN_MANIFEST}" ]]; then
      RESUME_ARGS=(--resume latest)
    fi

    COMMAND=(
      "${GPU_PYTHON}"
      src/seek/training/foundation_model_training.py
      run
      --size "${SIZE}"
      --model "${MODEL}"
      --profile "${PROFILE}"
      --run-name "${RUN_NAME}"
      --device "${DEVICE}"
      --context-length "${CONTEXT_LENGTH}"
      --micro-batch-size "${MICRO_BATCH_SIZE}"
      --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}"
      --planned-total-steps "${PLANNED_TOTAL_STEPS}"
      --stop-after-step "${TARGET_STEP}"
      --mixed-precision "${MIXED_PRECISION}"
      --checkpoint-every-steps "${CHECKPOINT_EVERY_STEPS}"
      --evaluate-every-steps "${EVALUATE_EVERY_STEPS}"
      --periodic-tuning-batches "${PERIODIC_TUNING_BATCHES}"
      --no-full-tuning-at-end
      --no-prepare-if-missing
      "${RESUME_ARGS[@]}"
    )

    echo
    echo "--- TRAIN TO EXPOSURE ${TARGET_INDEX}/8 (${EVAL_TIER^^}) ---"
    echo "Target tokens: ${TARGET_TOKENS}; target optimizer step: ${TARGET_STEP}"
    printf 'Command:'
    printf ' %q' "${COMMAND[@]}"
    printf '\n'
    "${COMMAND[@]}"
  elif [[ ! -d "${CHECKPOINT}" ]]; then
    echo "Error: run is already at step ${CURRENT_STEP}, but the required checkpoint" >&2
    echo "is unavailable for exposure ${TARGET_INDEX}/8: ${CHECKPOINT}" >&2
    echo "Cannot reconstruct an immutable scientific milestone after it was pruned." >&2
    exit 1
  fi

  "${GPU_PYTHON}" scripts/publish_scaling_checkpoint.py \
    --run-root "${RUN_ROOT}" \
    --checkpoint "${CHECKPOINT}" \
    --planned-total-tokens "${PLANNED_TOTAL_TOKENS}" \
    --planned-total-steps "${PLANNED_TOTAL_STEPS}" \
    --target-index "${TARGET_INDEX}" \
    --target-count 8 \
    --target-tokens "${TARGET_TOKENS}" \
    --target-step "${TARGET_STEP}" \
    --evaluation-tier "${EVAL_TIER}"
done

echo
echo "=== SCALING TRAINING COMPLETE ==="
echo "Run:                  ${RUN_NAME}"
echo "Planned total tokens: ${PLANNED_TOTAL_TOKENS}"
echo "Scientific milestones: ${RUN_ROOT}/milestones"
echo "Evaluation workers may consume READY milestones independently."
