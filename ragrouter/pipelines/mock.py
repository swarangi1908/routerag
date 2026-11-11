"""Simulated pipelines for the mock profile and tests: no GPU, Qdrant or LightRAG.

Accuracy, latency and token numbers are invented to resemble the hypotheses
(vector cheap and fine on single-hop; graph costly and better on multi-hop and
global), so every code path has something non-trivial to do. Mock results say
nothing about the real systems.

State (which documents are indexed, what indexing cost) is kept in a small JSON
file under the index directory, so snapshot/restore and separate CLI
invocations behave like the real pipelines.
"""
from __future__ import annotations

import asyncio
import json
import random
import shutil
from pathlib import Path

from ..types import Retrieval, Usage
from .base import Pipeline

# P(the context lets the generator answer correctly), by question type.
P_CORRECT = {"vector": {"single": 0.75, "multi": 0.30, "global": 0.25, "update": 0.9},
             "graph": {"single": 0.75, "multi": 0.65, "global": 0.80, "update": 0.9}}
RETRIEVAL_S = {"vector": 0.004, "graph": 0.015}
CONTEXT_WORDS = {"vector": 900, "graph": 6000}
CORRECT, WRONG = "[[mock-correct]]", "[[mock-wrong]]"
GRAPH_STAGES = ("extraction", "merge", "query_keywords")


def qtype_of(question: str) -> str:
    q = question.lower()
    if any(c in q for c in ("themes", "trends", "patterns", "common overall")):
        return "global"
    if "what is new" in q:
        return "update"
    return "multi" if question[0].isupper() else "single"


class MockPipeline(Pipeline):
    def __init__(self, name: str, working_dir: str, seed: int = 0):
        self.name, self.seed, self.working_dir = name, seed, Path(working_dir)

    # ---- state on disk
    def _load(self) -> dict:
        f = self.working_dir / "mock_state.json"
        return json.loads(f.read_text()) if f.exists() else {"doc_ids": [], "log": []}

    def _save(self, state: dict) -> None:
        self.working_dir.mkdir(parents=True, exist_ok=True)
        (self.working_dir / "mock_state.json").write_text(json.dumps(state))
        self._docs = set(state["doc_ids"])

    # ---- indexing
    def _entry(self, docs) -> dict:
        nbytes = sum(d.nbytes for d in docs)
        if self.name == "graph":
            stages = {"extraction": {"prompt": nbytes // 3, "completion": nbytes // 20, "calls": len(docs)},
                      "merge": {"prompt": nbytes // 30, "completion": nbytes // 100, "calls": len(docs) // 5},
                      "query_keywords": {"prompt": 0, "completion": 0, "calls": 0}}
            return {"wall_s": nbytes / 2e5, "stages": stages}
        return {"wall_s": nbytes / 5e6, "stages": {"chunk_s": 0.0, "embed_s": nbytes / 5e6, "upload_s": 0.0, "hnsw_s": 0.0}}

    def _stats_from(self, docs, entries, state):
        if self.name == "graph":
            stages = {s: {k: sum(e["stages"][s][k] for e in entries) for k in ("prompt", "completion", "calls")}
                      for s in GRAPH_STAGES}
            usage = Usage(*(sum(stages[s][k] for s in GRAPH_STAGES) for k in ("prompt", "completion", "calls")))
            extra = {"entities": len(state["doc_ids"]) * 4, "relations": len(state["doc_ids"]) * 6}
        else:
            stages = {k: sum(e["stages"][k] for e in entries) for k in ("chunk_s", "embed_s", "upload_s", "hnsw_s")}
            usage, extra = Usage(), {"chunks": len(state["doc_ids"]) * 2}
        return self._stats(docs, sum(e["wall_s"] for e in entries), usage, stages, **extra)

    async def build(self, docs, resume: bool = False):
        if not resume:
            self._save({"doc_ids": [], "log": []})
        await self.insert(docs)
        return self.total_stats(docs)

    async def insert(self, docs):
        state = self._load()
        new = [d for d in docs if d.doc_id not in set(state["doc_ids"])]
        entry = self._entry(new)
        state["doc_ids"] += [d.doc_id for d in new]
        state["log"].append(entry)
        self._save(state)
        await asyncio.sleep(0.001)
        return self._stats_from(docs, [entry], state)

    def total_stats(self, docs):
        state = self._load()
        return self._stats_from(docs, state["log"], state)

    async def snapshot(self, dst) -> None:
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(self.working_dir, dst)

    async def restore(self, src) -> None:
        if not Path(src).exists():
            raise FileNotFoundError(src)
        shutil.rmtree(self.working_dir, ignore_errors=True)
        shutil.copytree(src, self.working_dir)
        self._docs = set(self._load()["doc_ids"])

    async def delete_docs(self, doc_ids) -> None:
        state = self._load()
        state["doc_ids"] = [i for i in state["doc_ids"] if i not in set(doc_ids)]
        self._save(state)

    def storage_bytes(self) -> int:
        return len(self._load()["doc_ids"]) * (9000 if self.name == "graph" else 2500)

    # ---- retrieval
    async def open(self) -> None:
        self._docs = set(self._load()["doc_ids"])

    async def retrieve(self, question: str, qvec=None) -> Retrieval:
        if not hasattr(self, "_docs"):
            await self.open()
        rng = random.Random(f"{self.seed}/{self.name}/{question}")
        await asyncio.sleep(RETRIEVAL_S[self.name] * rng.uniform(0.7, 1.6))
        qtype = qtype_of(question)
        ok = rng.random() < P_CORRECT[self.name][qtype]
        if qtype == "update" and "u0" not in self._docs:
            ok = False  # the update documents are not in the index
        usage = Usage(350, 35, 1) if self.name == "graph" else Usage()
        ids = [("d0#0" if qtype == "single" else "d1#0") if ok else "d9#0"] if self.name == "vector" else []
        return Retrieval([(CORRECT if ok else WRONG) + " lorem" * CONTEXT_WORDS[self.name]], ids, usage)
