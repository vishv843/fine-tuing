"""Evaluation harness: scores the rule baseline or a (base / LoRA-tuned) model on a split.

Metrics:
  json_valid     output parses to an object
  schema_valid   parsed call passes the tool schema validator
  tool_acc       predicted tool == gold tool
  arg_acc        predicted arguments == gold arguments (case-insensitive strings)
  call_acc       tool and arguments both correct (complete-call accuracy)
  exec_acc       call produces the same outcome/state as the gold call in the simulated API

Examples:
  python evaluate.py --mode rule  --split test --name rule
  python evaluate.py --mode model --split val  --name base
  python evaluate.py --mode model --split val  --name ft1 --adapter runs/ft1/adapter
"""
import argparse
import json
import os

import torch

from tool_spec import parse_output, validate_call
from simulated_api import same_outcome


def norm(x):
    if isinstance(x, str):
        return x.strip().lower()
    if isinstance(x, dict):
        return {k: norm(v) for k, v in x.items()}
    if isinstance(x, list):
        return [norm(v) for v in x]
    return x


def score_row(gold, pred_text, pred_obj):
    gold_call = {"tool": gold["tool"], "arguments": gold["arguments"]}
    r = {"id": gold["id"], "unseen_template": gold["unseen_template"], "gold_tool": gold["tool"],
         "gold_arguments": gold["arguments"], "raw_output": pred_text}
    r["json_valid"] = isinstance(pred_obj, dict) and "tool" in pred_obj and "arguments" in pred_obj
    r["pred_tool"] = pred_obj.get("tool") if r["json_valid"] else None
    r["pred_arguments"] = pred_obj.get("arguments") if r["json_valid"] else None
    r["schema_valid"] = r["json_valid"] and not validate_call(pred_obj)
    r["tool_ok"] = r["json_valid"] and r["pred_tool"] == gold["tool"]
    r["arg_ok"] = r["json_valid"] and isinstance(r["pred_arguments"], dict) and \
        norm(r["pred_arguments"]) == norm(gold["arguments"])
    r["call_ok"] = r["tool_ok"] and r["arg_ok"]
    r["exec_ok"] = bool(r["schema_valid"]) and same_outcome(
        {"tool": pred_obj["tool"], "arguments": pred_obj["arguments"]}, gold_call)
    return r


def summarize(rows):
    n = len(rows)

    def rate(key, subset=rows):
        return round(100.0 * sum(bool(r[key]) for r in subset) / max(1, len(subset)), 2)

    # Per-row flags are named *_ok; the summary reports them as *_acc percentages.
    flags = {"json_valid": "json_valid", "schema_valid": "schema_valid", "tool_acc": "tool_ok",
             "arg_acc": "arg_ok", "call_acc": "call_ok", "exec_acc": "exec_ok"}
    summary = {name: rate(flag) for name, flag in flags.items()}
    summary["n"] = n
    seen = [r for r in rows if not r["unseen_template"]]
    unseen = [r for r in rows if r["unseen_template"]]
    summary["by_unseen_template"] = {
        "seen": {"call_acc": rate("call_ok", seen)} if seen else None,
        "unseen": {"call_acc": rate("call_ok", unseen)} if unseen else None,
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rule", "model"], required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--quant", default="none", choices=["none", "int8", "nf4"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    with open(os.path.join(args.data_dir, f"{args.split}.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if args.limit:
        rows = rows[: args.limit]

    raw_outputs = []
    if args.mode == "rule":
        import rule_baseline
        for r in rows:
            obj = rule_baseline.predict(r["text"])
            raw_outputs.append((json.dumps(obj), obj))
    else:
        from model_utils import DEFAULT_MODEL, load_model, generate
        tok, model = load_model(args.model_id or DEFAULT_MODEL, args.adapter, args.quant)
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            texts = generate(tok, model, [r["text"] for r in batch])
            raw_outputs.extend((t, parse_output(t)) for t in texts)
            torch.cuda.empty_cache()  # return cached blocks between batches

    scored = [score_row(r, text, obj) for r, (text, obj) in zip(rows, raw_outputs)]
    summary = summarize(scored)
    summary["name"], summary["split"] = args.name, args.split

    os.makedirs(args.results_dir, exist_ok=True)
    stem = os.path.join(args.results_dir, f"{args.name}_{args.split}")
    with open(stem + "_preds.jsonl", "w", encoding="utf-8") as f:
        for s in scored:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(stem + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
