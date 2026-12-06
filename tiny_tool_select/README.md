# Tiny Models for API Tool Selection — GPU Experiment Kit

Implements the pipeline in the project proposal for a GPU machine: a ~0.8B model
(`Qwen/Qwen3.5-0.8B`) is LoRA fine-tuned to map natural-language requests to JSON tool calls
over 10 simulated tools. The larger general-purpose baseline is excluded, per the scope decision.

## Files

| File | Purpose |
|---|---|
| `tool_spec.py` | 10 tool JSON schemas, output validator, prompt format, output parser |
| `simulated_api.py` | In-memory simulated API for execution-correctness checks |
| `generate_dataset.py` | Template generator: train/val/test, unseen-template holdout, missing-info cases |
| `rule_baseline.py` | Rule-based (keyword/regex) baseline, CPU only |
| `model_utils.py` | Model loading (bf16 / int8 / nf4) and batched generation |
| `evaluate.py` | Metrics: JSON validity, schema validity, tool/argument/complete-call/execution accuracy |
| `train_lora.py` | LoRA SFT (loss on the JSON output only) |
| `analyze_failures.py` | Failure categories, confusion pairs, round-2 oversampling plan |
| `serve_api.py` | FastAPI service: text → model → validation → simulated API |
| `benchmark.py` | Latency, throughput, peak GPU memory, model size, approximate cost |
| `setup_gpu.sh` | Installs venv, CUDA PyTorch, requirements, pre-downloads the model |
| `run_pipeline.sh` | Runs the full experiment end to end |

## Quick start

Requires Linux, an NVIDIA GPU with a working driver (≥ 16 GB VRAM recommended), and Python 3.10+.

```bash
cd "/home/vishv/UVA/AI Systems/project/tiny_tool_select"
bash setup_gpu.sh                       # one-time install
bash run_pipeline.sh                    # full experiment
```

Optional variants:

```bash
bash run_pipeline.sh --quant                          # also run int8/nf4 quantization experiment
GPU_HOURLY_USD=0.90 bash run_pipeline.sh              # add approximate serving-cost estimates
TORCH_INDEX=https://download.pytorch.org/whl/cu128 bash setup_gpu.sh   # if your driver needs cu128
PYTHON=python3.11 bash setup_gpu.sh                   # use a specific interpreter
```

Serve the final model:

```bash
source .venv/bin/activate
ADAPTER_DIR=runs/ft2/adapter uvicorn serve_api:app --host 0.0.0.0 --port 8000
curl -s localhost:8000/call -H 'Content-Type: application/json' \
     -d '{"text": "Remind me to submit my assignment tomorrow at 9 AM."}'
```

## Deploy the web demo

The web demo (`web/`) loads both models (original and fine-tuned) on one GPU. Deploy it on a
GPU host with Docker and the NVIDIA container toolkit.

```bash
cd tiny_tool_select
docker build -t tool-call-demo .
docker run --gpus all -p 8000:8000 \
  -v hf-cache:/app/.cache/huggingface \
  tool-call-demo
```

- The base model is downloaded on first start. The `hf-cache` volume keeps it between restarts.
- The fine-tuned adapter is baked into the image from `runs/ft1/adapter`. To serve a different
  adapter, set `ADAPTER_DIR` to its path inside the container.
- Health check: `GET /health` returns `{"status": "ok"}` once both models are loaded.
- Use one worker only (the default in the Dockerfile). Both models share one process.
- Without a GPU the container fails at startup, because the models are loaded to `cuda`.

Run without Docker on a GPU machine:

```bash
uvicorn web.demo_server:app --host 0.0.0.0 --port 8000
```

## Outputs

- `results/<name>_<split>_summary.json` — accuracy metrics (`rule`, `base`, `ft1`, `ft2`)
- `results/<name>_<split>_preds.jsonl` — per-example predictions and flags
- `results/ft1_val_failures.json` — failure categories and confusion pairs
- `results/benchmark_<name>.json` — efficiency measurements on the same 300-request workload
- `runs/*/adapter/` — LoRA adapters; `logs/` — training and benchmark logs

## Methodology notes

- **Splits:** train 8000 / val 1000 / test 1000. Test is half seen-template and half holdout-template
  examples (phrasings never used in training). Val and test are generated before train with separate
  seeds, so they are identical across rounds.
- **Missing information:** templates that omit optional slots; the gold call then omits those arguments.
- **Round 2:** the tools that fail most in validation (plus gold tools of the most common confusions)
  are sampled 2× in the training data. The test set is untouched until the final comparison.
- **Execution correctness:** the predicted call and the gold call are each run on a fresh copy of the
  simulated state; they count as correct if the outcome and resulting state match.
- **Rule baseline:** tests whether a neural model is needed. Argument extraction is heuristic, so its
  argument accuracy is expected to be low.
- **Teacher model:** the proposal allows LLM-generated data from a larger teacher. This kit uses only
  templates. Adding teacher data would be an extension to `generate_dataset.py`.

## Things to check on first run

1. `MODEL_ID` defaults to `Qwen/Qwen3.5-0.8B`. Qwen3.5 may be a vision-language architecture. If
   `AutoModelForCausalLM` fails to load it, switch `model_utils.load_model` to
   `AutoModelForImageTextToText`, and check that `target_modules="all-linear"` does not attach LoRA to
   the vision tower.
2. The first `setup_gpu.sh` run downloads the model (about 2 GB).
3. Use `--limit 50` on `evaluate.py` for a quick smoke test before the full run.
