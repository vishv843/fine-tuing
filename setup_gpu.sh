#!/usr/bin/env bash
# Install everything needed for the tiny tool-selection project on a Linux machine with an NVIDIA GPU.
#
# Usage:
#   bash setup_gpu.sh
#
# Optional environment overrides:
#   PYTHON=python3.11          interpreter to create the venv with (default: python3)
#   TORCH_INDEX=...            PyTorch wheel index matching your driver/CUDA (default: cu126)
#   MODEL_ID=Qwen/Qwen3.5-0.8B model to pre-download from Hugging Face
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-0.8B}"
VENV=".venv"

echo "== 1/6 Checking GPU and driver =="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Install the NVIDIA driver first." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "== 2/6 Checking Python =="
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ required"'
"$PY" -c 'import venv' 2>/dev/null || { echo "ERROR: python venv module missing (apt install python3-venv)" >&2; exit 1; }

echo "== 3/6 Creating virtual environment in $VENV =="
[ -d "$VENV" ] || "$PY" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip wheel

echo "== 4/6 Installing CUDA-enabled PyTorch and project requirements =="
pip install --index-url "$TORCH_INDEX" torch
pip install -r requirements.txt
pip install bitsandbytes || echo "WARNING: bitsandbytes failed to install; int8/nf4 experiments will be skipped."

echo "== 5/6 Verifying PyTorch can see the GPU =="
python - <<'EOF'
import torch
assert torch.cuda.is_available(), "PyTorch cannot see CUDA. Check the TORCH_INDEX matches your driver."
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU", torch.cuda.get_device_name(0))
EOF

echo "== 6/6 Pre-downloading model $MODEL_ID =="
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_ID'))"

echo
echo "Setup complete. Next: bash run_pipeline.sh"
