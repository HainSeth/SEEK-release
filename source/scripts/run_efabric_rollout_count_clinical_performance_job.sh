#!/usr/bin/env bash
set -Eeuo pipefail

# Submit-and-forget CPU Job for the retained-artifact rollout-count clinical
# performance experiment. The Python analysis is itself resumable at durable
# (model, panel) work-unit boundaries.

SOURCE_ROOT="${SEEK_SOURCE_ROOT:-${HOME}/seek}"
AI_ENV_BRANCH="${AI_RESEARCH_ENV_BRANCH:-main}"
CPU_ENV_NAME="${AI_RESEARCH_ENV_CPU_ENV_NAME:-ai-research-env}"
MAMBA_ROOT_PREFIX="${AI_RESEARCH_ENV_MAMBA_ROOT_PREFIX:-${HOME}/.micromamba}"
export MAMBA_ROOT_PREFIX
CPU_PYTHON="${MAMBA_ROOT_PREFIX}/envs/${CPU_ENV_NAME}/bin/python"
ORIGINAL_ARGS=("$@")

if [[ "${SEEK_JOB_SNAPSHOT_READY:-0}" != "1" ]]; then
  git -C "${SOURCE_ROOT}" rev-parse --git-dir >/dev/null
  DIRTY="$(git -C "${SOURCE_ROOT}" status --porcelain --untracked-files=no)"
  if [[ -n "${DIRTY}" ]]; then
    echo "Error: tracked changes exist in ${SOURCE_ROOT}; commit/stash before launching." >&2
    exit 1
  fi
  COMMIT="$(git -C "${SOURCE_ROOT}" rev-parse HEAD)"
  SHORT="${COMMIT:0:12}"
  SNAPSHOT="${SEEK_JOB_SNAPSHOT_BASE:-${HOME}/seek-job-snapshots}/${SHORT}"
  PARENT="$(dirname "${SNAPSHOT}")"
  mkdir -p "${PARENT}"
  exec 9>"${PARENT}/.${SHORT}.lock"
  flock 9
  if [[ ! -e "${SNAPSHOT}/.git" ]]; then
    git -C "${SOURCE_ROOT}" worktree add --detach "${SNAPSHOT}" "${COMMIT}"
  fi
  OBSERVED="$(git -C "${SNAPSHOT}" rev-parse HEAD)"
  [[ "${OBSERVED}" == "${COMMIT}" ]] || { echo "Error: snapshot commit mismatch" >&2; exit 1; }
  for shared in data models reports; do
    mkdir -p "${SOURCE_ROOT}/${shared}"
    dest="${SNAPSHOT}/${shared}"
    if [[ -L "${dest}" ]]; then
      :
    elif [[ -e "${dest}" ]]; then
      if [[ -n "$(git -C "${SNAPSHOT}" ls-files -- "${shared}")" ]]; then
        echo "Error: refusing to replace tracked snapshot ${shared}" >&2
        exit 1
      fi
      rm -rf "${dest}"
      ln -s "${SOURCE_ROOT}/${shared}" "${dest}"
    else
      ln -s "${SOURCE_ROOT}/${shared}" "${dest}"
    fi
  done
  flock -u 9
  echo "Pinned SEEK commit: ${COMMIT}"
  echo "Job snapshot:       ${SNAPSHOT}"
  export SEEK_JOB_SNAPSHOT_READY=1
  export SEEK_JOB_PROJECT_ROOT="${SNAPSHOT}"
  exec bash "${SNAPSHOT}/scripts/run_efabric_rollout_count_clinical_performance_job.sh" "${ORIGINAL_ARGS[@]}"
fi

PROJECT_ROOT="${SEEK_JOB_PROJECT_ROOT:-${SOURCE_ROOT}}"
mkdir -p "${HOME}/.ai-research-env"
exec 8>"${HOME}/.ai-research-env/efabric-cpu-bootstrap.lock"
flock 8
bash <(curl -fsSL https://raw.githubusercontent.com/eotles/ai-research-env/main/scripts/bootstrap-efabric-cpu.sh) \
  --branch "${AI_ENV_BRANCH}" \
  --no-shell
flock -u 8

[[ -x "${CPU_PYTHON}" ]] || { echo "Error: CPU Python missing: ${CPU_PYTHON}" >&2; exit 1; }
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-2}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${HOME}/.cache/matplotlib}"

cd "${PROJECT_ROOT}"
if (( ${#ORIGINAL_ARGS[@]} == 0 )); then
  ORIGINAL_ARGS=(--jobs 8 --subset-replicates 100 --replicate-batch-size 10 --heartbeat-seconds 15)
fi

echo "=== EFABRIC ROLLOUT-COUNT CLINICAL PERFORMANCE JOB ==="
echo "project snapshot: ${PROJECT_ROOT}"
echo "CPU Python:       ${CPU_PYTHON}"
echo "arguments:        ${ORIGINAL_ARGS[*]}"
exec "${CPU_PYTHON}" scripts/analyze_rollout_count_clinical_performance.py "${ORIGINAL_ARGS[@]}"
