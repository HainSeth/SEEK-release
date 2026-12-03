#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${VLLM_ENV_DIR:-${ROOT}/.venv-vllm}"
BASE_PYTHON="${VLLM_BASE_PYTHON:-python}"

printf '=== SEEK vLLM ENVIRONMENT SETUP ===\n'
printf 'Repository: %s\n' "${ROOT}"
printf 'Environment: %s\n' "${ENV_DIR}"
printf 'Base Python: %s\n' "${BASE_PYTHON}"

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  "${BASE_PYTHON}" -m venv "${ENV_DIR}"
fi

"${ENV_DIR}/bin/python" -m pip install --upgrade pip uv
"${ENV_DIR}/bin/uv" pip install \
  --python "${ENV_DIR}/bin/python" \
  --torch-backend=auto \
  vllm

"${ENV_DIR}/bin/python" - <<'PY'
import torch
import vllm

print("\n=== VLLM ENVIRONMENT READY ===")
print("vLLM:", vllm.__version__)
print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
