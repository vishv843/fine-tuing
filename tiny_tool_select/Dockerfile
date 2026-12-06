# Web demo image: original vs fine-tuned tool-call model.
# Needs an NVIDIA GPU at runtime (run with --gpus all, or the GPU option of your host).
#
# Build (from the tiny_tool_select folder):
#   docker build -t tool-call-demo .
# Run:
#   docker run --gpus all -p 8000:8000 tool-call-demo
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=8000

WORKDIR /app

# PyTorch with CUDA support (the wheels bundle the CUDA runtime; the host driver must be present).
RUN pip install --index-url https://download.pytorch.org/whl/cu124 torch

COPY requirements.txt .
RUN pip install -r requirements.txt

# App code, fine-tuned adapter (runs/ft1/adapter), and the web UI.
COPY . .

EXPOSE 8000

# Single worker: both models live in this process and requests are serialized with a lock.
CMD ["sh", "-c", "uvicorn web.demo_server:app --host 0.0.0.0 --port ${PORT} --workers 1"]
