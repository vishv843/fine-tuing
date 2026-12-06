"""Efficiency benchmark on a fixed workload (proposal Week 3-4 measurements).

Measures: single-request latency (p50/p95/mean), batched throughput (requests/s and output
tokens/s), peak GPU memory during inference, parameter count and weight size, and an
approximate serving cost from a user-supplied GPU hourly price.

Example:
  python benchmark.py --name ft2 --adapter runs/ft2/adapter --n 300 --batch-size 16 \
      --gpu-hourly-usd 0.90
"""
import argparse
import json
import os
import statistics
import time

import torch

from model_utils import DEFAULT_MODEL, generate, load_model


def dir_size_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total


def pct(values, p):
    values = sorted(values)
    k = max(0, min(len(values) - 1, int(round(p / 100 * (len(values) - 1)))))
    return values[k]


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--quant", default="none", choices=["none", "int8", "nf4"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--gpu-hourly-usd", type=float, default=None,
                    help="GPU rental price per hour; enables approximate cost estimates")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    with open(os.path.join(args.data_dir, "test.jsonl"), encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for _, line in zip(range(args.n), f)]

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tok, model = load_model(args.model_id, args.adapter, args.quant)
    load_seconds = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    # Warm-up (kernel compilation / cache allocation) is excluded from all timings.
    generate(tok, model, texts[:3], args.max_new_tokens)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # 1) Single-request latency (batch size 1).
    latencies, out_tokens = [], []
    for text in texts:
        outs, dt = timed(lambda: generate(tok, model, [text], args.max_new_tokens))
        latencies.append(dt * 1000)
        out_tokens.append(len(tok(outs[0], add_special_tokens=False)["input_ids"]))
    single = {
        "p50_ms": round(pct(latencies, 50), 2),
        "p95_ms": round(pct(latencies, 95), 2),
        "mean_ms": round(statistics.mean(latencies), 2),
        "tokens_per_s": round(sum(out_tokens) / (sum(latencies) / 1000), 2),
    }
    peak_single_mb = torch.cuda.max_memory_allocated() / 2**20

    # 2) Batched throughput.
    torch.cuda.empty_cache()  # outside the timed loops
    torch.cuda.reset_peak_memory_stats()
    batch_tokens, t_total = 0, 0.0
    for i in range(0, len(texts), args.batch_size):
        batch = texts[i:i + args.batch_size]
        outs, dt = timed(lambda: generate(tok, model, batch, args.max_new_tokens))
        t_total += dt
        batch_tokens += sum(len(tok(o, add_special_tokens=False)["input_ids"]) for o in outs)
        torch.cuda.empty_cache()
    throughput = {
        "batch_size": args.batch_size,
        "requests_per_s": round(len(texts) / t_total, 2),
        "output_tokens_per_s": round(batch_tokens / t_total, 2),
    }
    peak_batch_mb = torch.cuda.max_memory_allocated() / 2**20

    cost = None
    if args.gpu_hourly_usd is not None:
        usd_per_s = args.gpu_hourly_usd / 3600
        cost = {
            "assumed_gpu_usd_per_hour": args.gpu_hourly_usd,
            "usd_per_1M_requests_batched": round(usd_per_s / throughput["requests_per_s"] * 1e6, 4),
            "usd_per_1M_requests_single_stream": round(usd_per_s * single["mean_ms"] / 1000 * 1e6, 4),
            "note": "approximate: GPU time only, ignores host, storage, and idle time",
        }

    result = {
        "name": args.name,
        "adapter": args.adapter,
        "quant": args.quant,
        "gpu": torch.cuda.get_device_name(0),
        "n_requests": len(texts),
        "max_new_tokens": args.max_new_tokens,
        "model_load_seconds": round(load_seconds, 2),
        "params": n_params,
        "in_memory_weight_mb": round(weight_bytes / 2**20, 1),
        "adapter_disk_mb": round(dir_size_bytes(args.adapter) / 2**20, 2) if args.adapter else None,
        "peak_gpu_mem_single_mb": round(peak_single_mb, 1),
        "peak_gpu_mem_batch_mb": round(peak_batch_mb, 1),
        "latency_single_stream": single,
        "throughput": throughput,
        "cost": cost,
    }
    os.makedirs(args.results_dir, exist_ok=True)
    out = os.path.join(args.results_dir, f"benchmark_{args.name}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
