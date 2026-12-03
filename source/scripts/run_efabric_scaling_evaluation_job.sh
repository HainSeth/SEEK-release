#!/usr/bin/env bash

set -Eeuo pipefail

# One-step EFabric entry point for SEEK scaling checkpoint evaluation.
#
# The persistent ~/seek checkout is the operator-facing source of truth. On the
# first invocation this launcher pins its current HEAD, creates/reuses an
# immutable detached worktree with persistent data/models/reports symlinked from
# the workspace, and re-executes from that snapshot. No manual snapshot setup is
# required.

SOURCE_ROOT="${SEEK_SOURCE_ROOT:-${HOME}/seek}"
PROJECT_ROOT="${SEEK_JOB_PROJECT_ROOT:-${SOURCE_ROOT}}"
GPU_ENV_NAME="${AI_RESEARCH_ENV_GPU_ENV_NAME:-ai-research-env-gpu}"
AI_ENV_BRANCH="${AI_RESEARCH_ENV_BRANCH:-main}"
MAMBA_ROOT_PREFIX="${AI_RESEARCH_ENV_MAMBA_ROOT_PREFIX:-${HOME}/.micromamba}"
export MAMBA_ROOT_PREFIX
GPU_PYTHON="${MAMBA_ROOT_PREFIX}/envs/${GPU_ENV_NAME}/bin/python"
ORIGINAL_ARGS=("$@")

export USE_TORCH="${USE_TORCH:-1}"
export USE_TF="${USE_TF:-0}"
export USE_FLAX="${USE_FLAX:-0}"

if [[ "${SEEK_JOB_SNAPSHOT_READY:-0}" != "1" ]]; then
  if [[ ! -d "${SOURCE_ROOT}" ]]; then
    echo "Error: persistent SEEK source checkout not found: ${SOURCE_ROOT}" >&2
    exit 1
  fi
  git -C "${SOURCE_ROOT}" rev-parse --git-dir >/dev/null

  TRACKED_DIRTY="$(git -C "${SOURCE_ROOT}" status --porcelain --untracked-files=no)"
  if [[ -n "${TRACKED_DIRTY}" ]]; then
    echo "Error: SEEK workspace has tracked uncommitted changes; commit/stash them before launching a Job." >&2
    git -C "${SOURCE_ROOT}" status --short --untracked-files=no >&2
    exit 1
  fi

  RESOLVED_COMMIT="$(git -C "${SOURCE_ROOT}" rev-parse HEAD)"
  SHORT_COMMIT="${RESOLVED_COMMIT:0:12}"
  SNAPSHOT_ROOT="${HOME}/seek-job-snapshots/${SHORT_COMMIT}"
  SNAPSHOT_PARENT="$(dirname "${SNAPSHOT_ROOT}")"
  mkdir -p "${SNAPSHOT_PARENT}"

  echo "=== RESOLVING IMMUTABLE SEEK EVALUATION JOB CODE ==="
  echo "Source checkout: ${SOURCE_ROOT}"
  echo "Workspace HEAD:  ${RESOLVED_COMMIT}"

  LOCK_FILE="${SNAPSHOT_PARENT}/.${SHORT_COMMIT}.lock"
  exec 9>"${LOCK_FILE}"
  flock 9

  if [[ -e "${SNAPSHOT_ROOT}/.git" ]]; then
    OBSERVED_COMMIT="$(git -C "${SNAPSHOT_ROOT}" rev-parse HEAD)"
    if [[ "${OBSERVED_COMMIT}" != "${RESOLVED_COMMIT}" ]]; then
      echo "Error: existing snapshot ${SNAPSHOT_ROOT} is ${OBSERVED_COMMIT}, expected ${RESOLVED_COMMIT}" >&2
      exit 1
    fi
  elif [[ -e "${SNAPSHOT_ROOT}" ]]; then
    echo "Error: snapshot path exists but is not a git worktree: ${SNAPSHOT_ROOT}" >&2
    exit 1
  else
    echo "Creating immutable SEEK snapshot: ${SNAPSHOT_ROOT}"
    git -C "${SOURCE_ROOT}" worktree add --detach "${SNAPSHOT_ROOT}" "${RESOLVED_COMMIT}"
  fi

  for shared in data models reports; do
    SOURCE_PATH="${SOURCE_ROOT}/${shared}"
    DEST_PATH="${SNAPSHOT_ROOT}/${shared}"
    mkdir -p "${SOURCE_PATH}"
    if [[ -L "${DEST_PATH}" ]]; then
      if [[ "$(readlink -f "${DEST_PATH}")" != "$(readlink -f "${SOURCE_PATH}")" ]]; then
        rm -f "${DEST_PATH}"
        ln -s "${SOURCE_PATH}" "${DEST_PATH}"
      fi
    elif [[ -e "${DEST_PATH}" ]]; then
      if [[ -n "$(git -C "${SNAPSHOT_ROOT}" ls-files -- "${shared}")" ]]; then
        echo "Error: refusing to replace tracked snapshot content under ${shared}" >&2
        exit 1
      fi
      rm -rf "${DEST_PATH}"
      ln -s "${SOURCE_PATH}" "${DEST_PATH}"
    else
      ln -s "${SOURCE_PATH}" "${DEST_PATH}"
    fi
  done

  flock -u 9

  echo "Pinned SEEK commit: ${RESOLVED_COMMIT}"
  echo "Job snapshot:       ${SNAPSHOT_ROOT}"

  export SEEK_JOB_PROJECT_ROOT="${SNAPSHOT_ROOT}"
  export SEEK_JOB_SNAPSHOT_READY=1
  exec bash "${SNAPSHOT_ROOT}/scripts/run_efabric_scaling_evaluation_job.sh" "${ORIGINAL_ARGS[@]}"
fi

if [[ ! -d "${PROJECT_ROOT}" ]]; then
  echo "Error: SEEK Job project root does not exist: ${PROJECT_ROOT}" >&2
  exit 1
fi
if [[ ! -f "${PROJECT_ROOT}/scripts/run_scaling_evaluation_checkpoint.py" ]]; then
  echo "Error: not a SEEK scaling Job snapshot: ${PROJECT_ROOT}" >&2
  exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "Error: curl is required to reconcile ai-research-env." >&2
  exit 1
fi

echo "=== SEEK EFABRIC SCALING EVALUATION JOB BOOTSTRAP ==="
echo "Project snapshot: ${PROJECT_ROOT}"
echo "GPU environment:  ${GPU_ENV_NAME}"
echo "ai-research-env:  ${AI_ENV_BRANCH}"
echo "Mamba root:       ${MAMBA_ROOT_PREFIX}"

bash <(curl -fsSL https://raw.githubusercontent.com/eotles/ai-research-env/main/scripts/bootstrap-efabric-gpu.sh) \
  --branch "${AI_ENV_BRANCH}" \
  --no-shell

bash <(curl -fsSL https://raw.githubusercontent.com/eotles/ai-research-env/main/scripts/bootstrap-efabric-vllm.sh) \
  --branch "${AI_ENV_BRANCH}" \
  --no-shell

if [[ ! -x "${GPU_PYTHON}" ]]; then
  echo "Error: canonical GPU Python not found after bootstrap: ${GPU_PYTHON}" >&2
  exit 1
fi

cd "${PROJECT_ROOT}"

echo
echo "=== LAUNCHING SEEK CHECKPOINT EVALUATOR ==="
printf 'Command:'
printf ' %q' "${GPU_PYTHON}" \
  "${PROJECT_ROOT}/scripts/run_scaling_evaluation_checkpoint.py" \
  --project-root "${PROJECT_ROOT}" "${ORIGINAL_ARGS[@]}"
printf '\n'

exec "${GPU_PYTHON}" \
  "${PROJECT_ROOT}/scripts/run_scaling_evaluation_checkpoint.py" \
  --project-root "${PROJECT_ROOT}" \
  "${ORIGINAL_ARGS[@]}"
