"""Side-by-side demo: original model vs LoRA fine-tuned model on example requests.

The built-in examples use phrasings that are NOT in the training templates, so they show
generalization, not memorization. Each example has a gold call, so the script marks each
output OK or WRONG.

Usage:
  python demo_compare.py                                   # built-in examples
  python demo_compare.py --text "Call mom at 6 pm tomorrow" # add your own request (no gold label)
  python demo_compare.py --adapter runs/ft1/adapter --out results/demo_compare.json
"""
import argparse
import gc
import json
import os

import torch

from evaluate import norm
from model_utils import DEFAULT_MODEL, generate, load_model
from tool_spec import parse_output, validate_call

# (request, gold tool, gold arguments)
EXAMPLES = [
    ("Schedule team sync tomorrow at 2 PM",
     "create_event", {"title": "team sync", "date": "tomorrow", "time": "14:00"}),
    ("Remind me to submit my assignment tomorrow at 9 AM.",
     "create_reminder", {"title": "submit my assignment", "date": "tomorrow", "time": "09:00"}),
    ("Text Bob, I'm running late",
     "send_message", {"recipient": "Bob", "message": "I'm running late"}),
    ("Find the budget file as an xlsx",
     "search_file", {"query": "budget", "file_type": "xlsx"}),
    ("Mark the budget review task as done",
     "complete_task", {"title": "budget review"}),
    ("Cancel my dentist appointment on March 3",
     "delete_event", {"title": "dentist appointment", "date": "2027-03-03"}),
    ("Hey, can you look up Priya's phone number?",
     "get_contact", {"name": "Priya"}),
]


def is_correct(obj, gold_tool, gold_args):
    return (isinstance(obj, dict) and obj.get("tool") == gold_tool
            and norm(obj.get("arguments")) == norm(gold_args))


def run_model(model_id, adapter, texts):
    tok, model = load_model(model_id, adapter)
    raws = generate(tok, model, texts)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()  # free VRAM before loading the next model
    return [(raw, parse_output(raw)) for raw in raws]


def fmt(raw, obj):
    return json.dumps(obj, ensure_ascii=False) if obj is not None else f"(not JSON) {raw.strip()[:120]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default="runs/ft1/adapter")
    ap.add_argument("--text", action="append", default=[], help="extra request(s) without a gold label")
    ap.add_argument("--out", default="results/demo_compare.json")
    args = ap.parse_args()

    items = [{"request": r, "gold_tool": t, "gold_arguments": a} for r, t, a in EXAMPLES]
    items += [{"request": r, "gold_tool": None, "gold_arguments": None} for r in args.text]
    texts = [it["request"] for it in items]

    print("Loading original model and running examples...")
    original = run_model(args.model_id, None, texts)
    print("Loading fine-tuned model (adapter: %s) and running examples..." % args.adapter)
    tuned = run_model(args.model_id, args.adapter, texts)

    results = []
    score = {"original": 0, "fine_tuned": 0, "labeled": 0}
    for i, it in enumerate(items):
        (o_raw, o_obj), (f_raw, f_obj) = original[i], tuned[i]
        rec = dict(it, original_output=o_raw, fine_tuned_output=f_raw,
                   original_errors=validate_call(o_obj) if isinstance(o_obj, dict) else ["not JSON"],
                   fine_tuned_errors=validate_call(f_obj) if isinstance(f_obj, dict) else ["not JSON"])
        if it["gold_tool"] is not None:
            rec["original_correct"] = is_correct(o_obj, it["gold_tool"], it["gold_arguments"])
            rec["fine_tuned_correct"] = is_correct(f_obj, it["gold_tool"], it["gold_arguments"])
            score["labeled"] += 1
            score["original"] += rec["original_correct"]
            score["fine_tuned"] += rec["fine_tuned_correct"]
        results.append(rec)

        print("\n" + "-" * 90)
        print(f"[{i + 1}] Request: {it['request']}")
        if it["gold_tool"] is not None:
            print(f"    Expected:   {json.dumps({'tool': it['gold_tool'], 'arguments': it['gold_arguments']}, ensure_ascii=False)}")
            print(f"    Original:   {'OK   ' if rec['original_correct'] else 'WRONG'}  {fmt(o_raw, o_obj)}")
            print(f"    Fine-tuned: {'OK   ' if rec['fine_tuned_correct'] else 'WRONG'}  {fmt(f_raw, f_obj)}")
        else:
            print(f"    Original:   {fmt(o_raw, o_obj)}")
            print(f"    Fine-tuned: {fmt(f_raw, f_obj)}")

    print("\n" + "=" * 90)
    if score["labeled"]:
        print(f"Complete-call correct on {score['labeled']} labeled examples:")
        print(f"  Original:   {score['original']}/{score['labeled']}")
        print(f"  Fine-tuned: {score['fine_tuned']}/{score['labeled']}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": score, "examples": results}, f, indent=2, ensure_ascii=False)
    print(f"Saved details to {args.out}")


if __name__ == "__main__":
    main()
