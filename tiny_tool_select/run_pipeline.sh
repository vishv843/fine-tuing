#!/usr/bin/env bash
# Runs the full experiment pipeline from the proposal on a GPU machine (after setup_gpu.sh).
#
# Usage:
#   bash run_pipeline.sh                 # core experiments
#   bash run_pipeline.sh --quant         # also run the optional int8/nf4 quantization experiment
#   GPU_HOURLY_USD=0.90 bash run_pipeline.sh   # include approximate serving-cost estimates
#
# Outputs: data/ data_round2/ results/ runs/ logs/
set -euo pipefail
cd "$(dirname "$0")"

RUN_QUANT=0
[ "${1:-}" = "--quant" ] && RUN_QUANT=1

# shellcheck disable=SC1091
source .venv/bin/activate
export MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-0.8B}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p data data_round2 results runs logs

COST_ARGS=()
[ -n "${GPU_HOURLY_USD:-}" ] && COST_ARGS=(--gpu-hourly-usd "$GPU_HOURLY_USD")

step() { echo; echo "===== $* ====="; }

step "1. Generate round-1 dataset (train/val/test)"
python generate_dataset.py --out-dir data --n-train 8000 --n-val 1000 --n-test 1000 --seed 0

step "2. Rule-based baseline (validation)"
python evaluate.py --mode rule --split val --name rule --data-dir data

step "3. Original un-tuned model (validation)"
python evaluate.py --mode model --split val --name base --data-dir data

step "4. LoRA fine-tuning, round 1"
python train_lora.py --data-dir data --out-dir runs/ft1 --epochs 2 --lr 2e-4 \
  --micro-bs 2 --grad-accum 8 2>&1 | tee logs/train_ft1.log

step "5. Round-1 model (validation)"
python evaluate.py --mode model --split val --name ft1 --adapter runs/ft1/adapter --data-dir data

step "6. Failure analysis on validation errors"
python analyze_failures.py --name ft1 --split val --data-dir data
OVERSAMPLE=$(python -c "import json; print(json.load(open('results/ft1_augment_plan.json'))['oversample'])")

step "7. Round-2 data: targeted oversampling of failing tools ($OVERSAMPLE)"
python generate_dataset.py --out-dir data_round2 --n-train 8000 --n-val 1000 --n-test 1000 \
  --seed 0 --oversample "$OVERSAMPLE"

step "8. LoRA fine-tuning, round 2"
python train_lora.py --data-dir data_round2 --out-dir runs/ft2 --epochs 2 --lr 2e-4 \
  --micro-bs 2 --grad-accum 8 2>&1 | tee logs/train_ft2.log

step "9. Round-2 model (validation)"
python evaluate.py --mode model --split val --name ft2 --adapter runs/ft2/adapter --data-dir data

step "10. FINAL: frozen models on the untouched test set"
python evaluate.py --mode rule  --split test --name rule --data-dir data
python evaluate.py --mode model --split test --name base --data-dir data
python evaluate.py --mode model --split test --name ft1 --adapter runs/ft1/adapter --data-dir data
python evaluate.py --mode model --split test --name ft2 --adapter runs/ft2/adapter --data-dir data

if [ "$RUN_QUANT" = "1" ]; then
  step "11. Optional: quantization experiment (int8 / nf4) on the test set"
  for q in int8 nf4; do
    python evaluate.py --mode model --split test --name "ft2_$q" --adapter runs/ft2/adapter \
      --quant "$q" --data-dir data
  done
fi

step "12. Efficiency benchmark (same 300-request workload, GPU)"
python benchmark.py --name base --n 300 --batch-size 4 "${COST_ARGS[@]}" 2>&1 | tee logs/bench_base.log
python benchmark.py --name ft2  --adapter runs/ft2/adapter --n 300 --batch-size 4 \
  "${COST_ARGS[@]}" 2>&1 | tee logs/bench_ft2.log
if [ "$RUN_QUANT" = "1" ]; then
  for q in int8 nf4; do
    python benchmark.py --name "ft2_$q" --adapter runs/ft2/adapter --quant "$q" --n 300 \
      --batch-size 4 "${COST_ARGS[@]}" 2>&1 | tee "logs/bench_ft2_$q.log"
  done
fi

step "Done. Summaries are in results/*_summary.json and results/benchmark_*.json"
