"""The query path (Phase 4), shared by the FastAPI app and the in-process harness.

One request: [embed the question once] -> policy picks a route (timed) ->
retrieve on that route -> shared generator -> one validated log record.

The question is embedded at most once. The embedding feeds the learned router
and vector retrieval; policies and routes that do not need it (always-graph)
skip it, so no policy pays for work it does not use.
"""
from __future__ import annotations

import asyncio
import time
import uuid

from ..records import RecordLog, error_record, validate
from .generator import Generator


class QueryService:
    def __init__(self, cfg: dict, pipelines: dict, policies: dict, embedder, llm, run_id: str,
                 log_path=None):
        self.cfg, self.pipelines, self.policies, self.embedder = cfg, pipelines, policies, embedder
        self.generator = Generator(llm, cfg)
        self.run_id = run_id
        self.log = RecordLog(log_path) if log_path else None
        self.timeout_s = cfg["service"]["timeout_s"]
        self._limit = asyncio.Semaphore(cfg["service"]["max_concurrency"])

    async def open(self) -> None:
        for p in self.pipelines.values():
            await p.open()

    async def close(self) -> None:
        for p in self.pipelines.values():
            await p.close()
        if self.log:
            self.log.close()

    async def restart(self) -> None:
        """Drop and reopen index connections (E2: fresh state between runs)."""
        for p in self.pipelines.values():
            await p.close()
            await p.open()

    async def _handle(self, question: str, policy_name: str, qid: str, qtype: str | None) -> tuple[dict, list[str]]:
        policy = self.policies[policy_name]
        t0 = time.perf_counter()
        qvec, embed_s = None, 0.0
        if policy.needs_embedding:
            qvec = await self.embedder.embed_query(question)
            embed_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        route = policy.route(question, qvec, qid)
        t2 = time.perf_counter()
        ret = await self.pipelines[route].retrieve(question, qvec)
        t3 = time.perf_counter()
        answer, gen, context_chars = await self.generator.generate(question, ret.contexts, qtype)
        t4 = time.perf_counter()
        return validate({
            "run_id": self.run_id, "qid": qid, "qtype": qtype, "policy": policy_name, "route": route,
            "router_s": t2 - t1, "retrieval_s": t3 - t2, "generation_s": t4 - t3, "total_s": t4 - t0,
            "prompt_tokens": gen.prompt, "completion_tokens": gen.completion,
            "extra_llm_calls": ret.usage.calls, "extra_prompt_tokens": ret.usage.prompt,
            "extra_completion_tokens": ret.usage.completion,
            "retrieved_ids": ret.ids, "answer": answer, "error": None, "timestamp": time.time(),
            "embed_s": embed_s, "context_chars": context_chars}), ret.contexts

    async def query(self, question: str, policy: str, qid: str | None = None, qtype: str | None = None,
                    with_contexts: bool = False):
        """Answer one question. Never raises: failures and timeouts come back as error records."""
        qid = qid or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        contexts: list[str] = []
        if policy not in self.policies:
            rec = error_record(self.run_id, qid, qtype, policy, f"unknown policy {policy!r}", 0.0)
        else:
            try:
                async with self._limit:
                    rec, contexts = await asyncio.wait_for(self._handle(question, policy, qid, qtype), self.timeout_s)
            except asyncio.TimeoutError:
                rec = error_record(self.run_id, qid, qtype, policy, f"timeout after {self.timeout_s} s",
                                   time.perf_counter() - t0)
            except Exception as e:  # logged as an error record, so the failure is counted, not hidden
                rec = error_record(self.run_id, qid, qtype, policy, f"{type(e).__name__}: {e}",
                                   time.perf_counter() - t0)
        if self.log:
            self.log.write(rec)
        return (rec, contexts) if with_contexts else rec


async def build_service(cfg: dict, slice_: str, policy_names, run_id: str, log_path=None, labels=None,
                        llm=None, embedder=None) -> QueryService:
    from ..pipelines import build_pipelines
    from ..pipelines.embedder import build_embedder
    from ..router.policies import build_policies
    from .llm import build_llm

    llm, embedder = llm or build_llm(cfg), embedder or build_embedder(cfg)
    svc = QueryService(cfg, build_pipelines(cfg, slice_, llm, embedder), build_policies(cfg, policy_names, labels),
                       embedder, llm, run_id, log_path)
    await svc.open()
    return svc
