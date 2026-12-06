"""Web demo: run one request through the original and the fine-tuned model and show each
tool call executed against the simulated API.

Run from the tiny_tool_select folder:
  uvicorn web.demo_server:app --host 0.0.0.0 --port 8000
Then open http://localhost:8000 in a browser.

Both models stay loaded on the GPU (about 3 GB total). Each request gets a fresh copy of the
simulated API state, so the executions are independent of each other.
"""
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from model_utils import DEFAULT_MODEL, generate, load_model
from simulated_api import execute, initial_state
from tool_spec import parse_output, validate_call

ROOT = Path(__file__).resolve().parent.parent
ADAPTER_DIR = Path(os.environ.get("ADAPTER_DIR", ROOT / "runs" / "ft1" / "adapter"))
INDEX = Path(__file__).resolve().parent / "index.html"

STATE = {}
LOCK = threading.Lock()  # one generation at a time on the GPU


@asynccontextmanager
async def lifespan(app):
    STATE["original"] = load_model(DEFAULT_MODEL, None)
    STATE["tuned"] = load_model(DEFAULT_MODEL, str(ADAPTER_DIR))
    yield
    STATE.clear()


app = FastAPI(title="Tool-call demo: original vs fine-tuned", lifespan=lifespan)


class CompareRequest(BaseModel):
    text: str


def run_one(name, text):
    tok, model = STATE[name]
    t0 = time.perf_counter()
    raw = generate(tok, model, [text])[0]
    latency_ms = round((time.perf_counter() - t0) * 1000)

    out = {"latency_ms": latency_ms, "raw_output": raw, "tool": None, "arguments": None,
           "valid": False, "errors": [], "execution": None, "state_changes": {}}
    obj = parse_output(raw)
    if obj is None:
        out["errors"] = ["output is not valid JSON"]
        return out

    out["tool"], out["arguments"] = obj.get("tool"), obj.get("arguments")
    out["errors"] = validate_call(obj)
    out["valid"] = not out["errors"]
    if out["valid"]:
        state, before = initial_state(), initial_state()
        ok, result = execute(obj, state)
        out["execution"] = {"ok": ok, "result": result}
        out["state_changes"] = {k: v for k, v in state.items() if v != before[k]}
    return out


@app.get("/")
def index():
    return FileResponse(INDEX)


@app.get("/health")
def health():
    loaded = sorted(STATE.keys())
    status = "ok" if {"original", "tuned"} <= set(loaded) else "loading"
    return {"status": status, "models_loaded": loaded}


@app.post("/api/compare")
def compare(req: CompareRequest):
    text = req.text.strip()[:500]
    if not text:
        raise HTTPException(status_code=400, detail="Enter a request first.")
    with LOCK:
        original = run_one("original", text)
        tuned = run_one("tuned", text)
    return {"request": text, "original": original, "fine_tuned": tuned}
