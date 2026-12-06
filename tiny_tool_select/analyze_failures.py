"""Categorize validation failures (proposal Week 3) and write a targeted-augmentation plan.

Categories (first match wins):
  invalid_json     output is not a parseable {"tool", "arguments"} object
  wrong_tool       tool name differs from gold (includes confusion between similar tools)
  invalid_schema   right tool, but fails the schema validator (bad enum/date/time format, unknown arg)
  missing_args     right tool, gold argument(s) omitted
  extra_args       right tool, arguments not in gold were added
  wrong_value      right tool and keys, but at least one value differs

Usage:
  python analyze_failures.py --name ft1 --data-dir data --results-dir results --top-k 3
"""
import argparse
import collections
import json
import os


def categorize(r):
    if not r["json_valid"]:
        return "invalid_json"
    if not r["tool_ok"]:
        return "wrong_tool"
    if not r["schema_valid"]:
        return "invalid_schema"
    pred_args = r["pred_arguments"] if isinstance(r["pred_arguments"], dict) else {}
    gold_keys, pred_keys = set(r["gold_arguments"]), set(pred_args)
    if gold_keys - pred_keys:
        return "missing_args"
    if pred_keys - gold_keys:
        return "extra_args"
    return "wrong_value"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--examples", type=int, default=5)
    args = ap.parse_args()

    with open(os.path.join(args.results_dir, f"{args.name}_{args.split}_preds.jsonl"), encoding="utf-8") as f:
        preds = [json.loads(line) for line in f]
    with open(os.path.join(args.data_dir, f"{args.split}.jsonl"), encoding="utf-8") as f:
        texts = {json.loads(line)["id"]: json.loads(line)["text"] for line in f}

    failures = [r for r in preds if not r["call_ok"]]
    by_cat = collections.defaultdict(list)
    confusion = collections.Counter()
    gold_tool_fail = collections.Counter()
    for r in failures:
        cat = categorize(r)
        r["category"] = cat
        by_cat[cat].append({"id": r["id"], "text": texts[r["id"]], "gold": {"tool": r["gold_tool"],
                            "arguments": r["gold_arguments"]}, "raw_output": r["raw_output"]})
        if cat == "wrong_tool":
            confusion[(r["gold_tool"], r["pred_tool"])] += 1
        gold_tool_fail[r["gold_tool"]] += 1

    report = {
        "name": args.name,
        "split": args.split,
        "n": len(preds),
        "n_failures": len(failures),
        "category_counts": {c: len(v) for c, v in sorted(by_cat.items(), key=lambda kv: -len(kv[1]))},
        "top_confused_pairs": [{"gold": g, "predicted": p, "count": c}
                               for (g, p), c in confusion.most_common(10)],
        "failures_by_gold_tool": dict(gold_tool_fail.most_common()),
        "examples": {c: v[: args.examples] for c, v in by_cat.items()},
    }
    out = os.path.join(args.results_dir, f"{args.name}_{args.split}_failures.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Plan for round-2 targeted augmentation: oversample the tools that fail most often
    # (and the gold tools of the most common confusions).
    focus = [t for t, _ in gold_tool_fail.most_common(args.top_k)]
    for (g, _), _ in confusion.most_common(args.top_k):
        if g not in focus:
            focus.append(g)
    plan = {"oversample": ",".join(focus)}
    with open(os.path.join(args.results_dir, f"{args.name}_augment_plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)

    print(json.dumps({k: report[k] for k in ["n", "n_failures", "category_counts",
                                             "top_confused_pairs"]}, indent=2))
    print("augmentation plan (oversample x2):", plan["oversample"])


if __name__ == "__main__":
    main()
