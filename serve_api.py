"""Lightweight HTTP API around the trained tiny model (proposal Week 3 deployment).

Pipeline per request: NL text -> model -> JSON parse -> schema validation -> simulated API.

Run:
  ADAPTER_DIR=runs/ft2/adapter uvicorn serve_api:app --host 0.0.0.0 --port 8000
Try:
  curl -s localhost:8000/call -H 'Content-Type: application/json' \
       -d '{"text": "Remind me to submit my assignment tomorrow at 9 AM."}'
"""
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from model_utils import DEFAULT_MODEL, generate, load_model
from simulated_api import execute, initial_state
from tool_spec import parse_output, validate_call

STATE = {}
LOCK = threading.Lock()  # one GPU request at a time; also guards the simulated API state


@asynccontextmanager
async def lifespan(app):
    adapter = os.environ.get("ADAPTER_DIR") or None
    quant = os.environ.get("QUANT", "none")
    tok, model = load_model(os.environ.get("MODEL_ID", DEFAULT_MODEL), adapter, quant)
    STATE.update(tok=tok, model=model, sim=initial_state(), adapter=adapter)
    yield
    STATE.clear()


app = FastAPI(title="Tiny tool-selection model", lifespan=lifespan)


class CallRequest(BaseModel):
    text: str
    execute: bool = True


@app.get("/health")
def health():
    return {"status": "ok" if "model" in STATE else "loading", "adapter": STATE.get("adapter")}


@app.post("/call")
def call(req: CallRequest):
    with LOCK:
        t0 = time.perf_counter()
        raw = generate(STATE["tok"], STATE["model"], [req.text])[0]
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        obj = parse_output(raw)
        response = {"raw_output": raw, "latency_ms": latency_ms, "tool": None,
                    "arguments": None, "valid": False, "errors": [], "execution": None}
        if obj is None:
            response["errors"] = ["invalid_json"]
            return response
        response["tool"], response["arguments"] = obj.get("tool"), obj.get("arguments")
        response["errors"] = validate_call(obj)
        response["valid"] = not response["errors"]
        if response["valid"] and req.execute:
            ok, result = execute(obj, STATE["sim"])
            response["execution"] = {"ok": ok, "result": result}
        return response
