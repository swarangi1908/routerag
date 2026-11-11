"""Per-query log schema (P0.7) and the cost function (P0.8).

One record is written for every request, by the API and by every experiment.
`prompt_tokens` / `completion_tokens` are the answer-generation call; the
`extra_*` fields are any other LLM calls the route made (LightRAG's query-time
keyword extraction), so the graph route's hidden cost is visible per query.

The question is embedded at most once per request. When the policy needs the
embedding (the learned router) the service computes it up front and reports it
as `embed_s`, outside `router_s` and `retrieval_s`; otherwise the vector route
embeds inside retrieval and the time is part of `retrieval_s`. `total_s` always
includes it, so compare policies on `total_s`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .types import ROUTES

SCHEMA = {  # field -> (types, required)
    "run_id": (str, True), "qid": (str, True), "qtype": ((str, type(None)), True),
    "policy": (str, True), "route": ((str, type(None)), True),
    "router_s": ((int, float), True), "retrieval_s": ((int, float), True),
    "generation_s": ((int, float), True), "total_s": ((int, float), True),
    "prompt_tokens": (int, True), "completion_tokens": (int, True),
    "extra_llm_calls": (int, True), "extra_prompt_tokens": (int, True), "extra_completion_tokens": (int, True),
    "retrieved_ids": (list, True), "answer": (str, True),
    "error": ((str, type(None)), True), "timestamp": ((int, float), True),
    "embed_s": ((int, float), False), "context_chars": (int, False),
}


def validate(rec: dict) -> dict:
    """Raise ValueError on a record that does not match the schema."""
    for name, (types, required) in SCHEMA.items():
        if name not in rec:
            if required:
                raise ValueError(f"record missing field {name!r}")
            continue
        if isinstance(rec[name], bool) or not isinstance(rec[name], types):
            raise ValueError(f"record field {name!r} has wrong type: {rec[name]!r}")
    if unknown := set(rec) - set(SCHEMA):
        raise ValueError(f"record has unknown fields {sorted(unknown)}")
    if rec["error"] is None and rec["route"] not in ROUTES:
        raise ValueError(f"record route must be one of {ROUTES}, got {rec['route']!r}")
    if any(rec[k] < 0 for k in ("router_s", "retrieval_s", "generation_s", "total_s", "prompt_tokens",
                                "completion_tokens", "extra_llm_calls")):
        raise ValueError("record has a negative time or token count")
    return rec


def error_record(run_id: str, qid: str, qtype, policy: str, error: str, total_s: float, route=None) -> dict:
    return validate({"run_id": run_id, "qid": qid, "qtype": qtype, "policy": policy, "route": route,
                     "router_s": 0.0, "retrieval_s": 0.0, "generation_s": 0.0, "total_s": total_s,
                     "prompt_tokens": 0, "completion_tokens": 0, "extra_llm_calls": 0, "extra_prompt_tokens": 0,
                     "extra_completion_tokens": 0, "retrieved_ids": [], "answer": "", "error": error,
                     "timestamp": time.time()})


class RecordLog:
    """Append-only JSONL writer; every record is validated on the way in."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("a")

    def write(self, rec: dict) -> None:
        self._f.write(json.dumps(validate(rec)) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


# --------------------------------------------------------------------------- cost (P0.8)
def tokens(rec: dict) -> int:
    return (rec["prompt_tokens"] + rec["completion_tokens"]
            + rec["extra_prompt_tokens"] + rec["extra_completion_tokens"])


def gpu_seconds(rec: dict, cost_cfg: dict) -> float:
    """Estimated GPU time for the record's tokens: tokens in / prefill rate + tokens out / decode rate.
    The two rates are measured once on the project GPU with `ragrouter bench-llm`."""
    return ((rec["prompt_tokens"] + rec["extra_prompt_tokens"]) / cost_cfg["prefill_tps"]
            + (rec["completion_tokens"] + rec["extra_completion_tokens"]) / cost_cfg["decode_tps"])


def cost_usd(rec: dict, cost_cfg: dict) -> float:
    """The one function that turns a log record into a cost."""
    return gpu_seconds(rec, cost_cfg) * cost_cfg["gpu_usd_per_hour"] / 3600


def wall_cost_usd(seconds: float, cost_cfg: dict) -> float:
    """Indexing cost: the GPU is dedicated to the job, so wall-clock time is GPU time."""
    return seconds * cost_cfg["gpu_usd_per_hour"] / 3600
