"""FastAPI app (P4.4 - P4.8).  Not yet run against a live stack.

    RAGROUTER_SLICE=100MB uvicorn ragrouter.serving.app:app --port 8080

POST /query {"question": "...", "policy": "learned"} -> the log record for that request
(answer, route, timings, tokens). GET /health for liveness.
Environment: RAGROUTER_SLICE (required), RAGROUTER_PROFILE, RAGROUTER_CONFIG_DIR,
RAGROUTER_POLICIES (comma-separated), RAGROUTER_SET (config overrides, "key=value;key=value").
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from ..config import load_config
from .service import build_service

DEFAULT_POLICIES = "always_vector,always_graph,heuristic,learned,random"


class QueryRequest(BaseModel):
    question: str
    policy: str = "learned"
    qid: str | None = None
    qtype: str | None = None  # optional; only selects the answer-length cap


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config(os.environ.get("RAGROUTER_CONFIG_DIR", "configs"), os.environ.get("RAGROUTER_PROFILE") or None,
                      [s for s in os.environ.get("RAGROUTER_SET", "").split(";") if s])
    slice_ = os.environ["RAGROUTER_SLICE"]
    names = os.environ.get("RAGROUTER_POLICIES", DEFAULT_POLICIES).split(",")
    run_id = f"api-{slice_}-{time.strftime('%Y%m%d-%H%M%S')}"
    log = Path(cfg["paths"]["results_dir"]) / run_id / "records.jsonl"
    app.state.service = await build_service(cfg, slice_, names, run_id, log)  # embedder loaded once (P4.5)
    yield
    await app.state.service.close()


app = FastAPI(title="rag-router", lifespan=lifespan)


@app.post("/query")
async def query(req: QueryRequest) -> dict:
    return await app.state.service.query(req.question, req.policy, req.qid, req.qtype)


@app.get("/health")
async def health() -> dict:
    svc = app.state.service
    return {"status": "ok", "run_id": svc.run_id, "policies": sorted(svc.policies)}
