"""Try your own requests against the original and the fine-tuned model.

Both models are loaded once. For each request you see both tool calls, whether they pass the
schema check, and the result of running the call on the simulated API.

Usage:
  python try_inputs.py                                     # interactive: empty line to quit
  python try_inputs.py --text "Call mom at 6 pm tomorrow"  # one request, then exit
  python try_inputs.py --text "A" --text "B"               # several requests, then exit
"""
import argparse
import json
from pathlib import Path

from model_utils import DEFAULT_MODEL, generate, load_model
from simulated_api import execute, initial_state
from tool_spec import parse_output, validate_call

ROOT = Path(__file__).resolve().parent
DEFAULT_ADAPTER = ROOT / "runs" / "ft1" / "adapter"


def run_one(tok, model, text):
    raw = generate(tok, model, [text])[0]
    result = {"raw": raw.strip(), "tool": None, "arguments": None,
              "errors": [], "valid": False, "execution": None}
    obj = parse_output(raw)
    if obj is None:
        result["errors"] = ["output is not valid JSON"]
        return result
    result["tool"], result["arguments"] = obj.get("tool"), obj.get("arguments")
    result["errors"] = validate_call(obj)
    result["valid"] = not result["errors"]
    if result["valid"]:
        ok, outcome = execute(obj, initial_state())  # fresh simulated state each time
        result["execution"] = f"{'OK' if ok else 'FAILED'}: {outcome}"
    return result


def show(label, r):
    status = "VALID" if r["valid"] else "INVALID"
    print(f"  {label:<11} [{status}]")
    if r["tool"] is None:
        print(f"              raw: {r['raw'][:200]}")
    else:
        print(f"              tool: {r['tool']}")
        print(f"              args: {json.dumps(r['arguments'], ensure_ascii=False)}")
    for err in r["errors"]:
        print(f"              error: {err}")
    if r["execution"]:
        print(f"              exec: {r['execution']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    ap.add_argument("--text", action="append", default=[], help="request to run (repeatable)")
    args = ap.parse_args()

    print("Loading original and fine-tuned models...")
    original = load_model(args.model_id, None)
    tuned = load_model(args.model_id, args.adapter)

    def handle(text):
        print(f"\nRequest: {text}")
        show("original", run_one(*original, text))
        show("fine-tuned", run_one(*tuned, text))

    if args.text:
        for text in args.text:
            handle(text)
        return

    print("Type a request and press Enter. Empty line to quit.")
    while True:
        try:
            text = input("\nrequest> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        handle(text)


if __name__ == "__main__":
    main()
