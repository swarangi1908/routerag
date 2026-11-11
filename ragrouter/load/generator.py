"""Load generator (P5.8 - P5.12).

closed loop  N clients; each sends its next question as soon as the last one returns.
open loop    requests arrive at a fixed rate whether or not earlier ones have finished,
             and latency is measured from the scheduled arrival time. A closed loop hides
             queueing delay when the server is overloaded; the open loop does not.

Both run for warmup_s + duration_s; requests that start during the warm-up are sent
but excluded from every measurement. The target is `send(query) -> log record`,
either the in-process service or the HTTP API.
"""
from __future__ import annotations

import asyncio
import itertools
import time

from ..eval.metrics import percentiles


def in_process(service, policy: str):
    async def send(q):
        return await service.query(q.question, policy, q.qid, q.qtype)

    return send


def over_http(url: str, policy: str, timeout_s: float = 600.0):
    """Target the FastAPI app. Returns (send, aclose)."""
    import httpx

    client = httpx.AsyncClient(base_url=url, timeout=timeout_s,
                               limits=httpx.Limits(max_connections=None, max_keepalive_connections=None))

    async def send(q):
        r = await client.post("/query", json={"question": q.question, "policy": policy, "qid": q.qid, "qtype": q.qtype})
        r.raise_for_status()
        return r.json()

    return send, client.aclose


def summarize(samples: list[dict], measured_s: float) -> dict:
    """p50/p95/p99, throughput and error rate over the measurement window (P5.12)."""
    ok = [s for s in samples if not s["error"]]
    out = {"n": len(samples), "n_err": len(samples) - len(ok),
           "error_rate": (len(samples) - len(ok)) / len(samples) if samples else float("nan"),
           "qps": len(ok) / measured_s if measured_s > 0 else float("nan")}
    out.update(percentiles([s["latency_s"] for s in ok]))
    if ok:
        out["mean_latency_s"] = sum(s["latency_s"] for s in ok) / len(ok)
        out["pct_graph"] = 100 * sum(s["route"] == "graph" for s in ok) / len(ok)
    return out


async def _call(send, q, start: float, t_measure: float, samples: list) -> None:
    try:
        rec = await send(q)
        err, route = rec.get("error"), rec.get("route")
    except Exception as e:  # transport failure: counted as an error, never dropped
        err, route = f"{type(e).__name__}: {e}", None
    end = time.perf_counter()
    if start >= t_measure:
        samples.append({"qid": q.qid, "qtype": q.qtype, "route": route, "latency_s": end - start,
                        "error": err, "start_s": start - t_measure})


async def closed_loop(send, queries, clients: int, warmup_s: float, duration_s: float) -> tuple[dict, list[dict]]:
    stream = itertools.cycle(queries)
    t0 = time.perf_counter()
    t_measure, t_end = t0 + warmup_s, t0 + warmup_s + duration_s
    samples: list[dict] = []

    async def client():
        while (now := time.perf_counter()) < t_end:
            await _call(send, next(stream), now, t_measure, samples)

    await asyncio.gather(*(client() for _ in range(clients)))
    last = max((s["start_s"] + s["latency_s"] for s in samples), default=duration_s)
    return {"mode": "closed", "clients": clients, **summarize(samples, max(duration_s, last))}, samples


async def open_loop(send, queries, rate_qps: float, warmup_s: float, duration_s: float) -> tuple[dict, list[dict]]:
    stream = itertools.cycle(queries)
    t0 = time.perf_counter()
    t_measure, n_total = t0 + warmup_s, int((warmup_s + duration_s) * rate_qps)
    samples, tasks = [], []
    for i in range(n_total):
        scheduled = t0 + i / rate_qps
        await asyncio.sleep(max(0.0, scheduled - time.perf_counter()))
        tasks.append(asyncio.create_task(_call(send, next(stream), scheduled, t_measure, samples)))
    await asyncio.gather(*tasks)
    return {"mode": "open", "rate_qps": rate_qps, **summarize(samples, duration_s)}, samples


def meets_slo(level: dict, slo: dict) -> bool:
    return bool(level.get("n")) and level["p99"] <= slo["p99_s"] and level["error_rate"] < slo["max_error_rate"]


def max_sustainable(levels: list[dict], slo: dict) -> dict | None:
    """P5.10: the highest-throughput load level with p99 under the limit and under 1% errors.
    With open-loop levels this is the maximum sustainable arrival rate; with closed-loop
    levels it is the highest client count that stays within the limit."""
    ok = [l for l in levels if meets_slo(l, slo)]
    return max(ok, key=lambda l: l["qps"]) if ok else None
