from __future__ import annotations

from pathlib import Path

from ..config import latest_run
from ..data.io import read_jsonl, write_jsonl
from ..load.collectors import GPUSampler, dump_vllm_metrics
from ..load.generator import closed_loop, in_process, open_loop, over_http
from ..records import cost_usd, gpu_seconds, tokens


def enrich(rec: dict, q, cfg: dict) -> dict:
    """A log record plus the question's metadata and its cost."""
    return {**rec, "question": q.question, "source": q.source, "split": q.split,
            "tokens": tokens(rec), "gpu_s": gpu_seconds(rec, cfg["cost"]), "cost_usd": cost_usd(rec, cfg["cost"])}


def load_e3_answers(cfg: dict, slice_: str) -> tuple[dict[str, dict[str, dict]], Path]:
    """{qid: {"vector": row, "graph": row}} from the latest finished E3 run on this slice."""
    run = latest_run(cfg, f"e3-{slice_}")
    by_qid: dict[str, dict[str, dict]] = {}
    for r in read_jsonl(run / "answers.jsonl"):
        by_qid.setdefault(r["qid"], {})[r["route"] or r["policy"].removeprefix("always_")] = r
    return {qid: by for qid, by in by_qid.items() if len(by) == 2}, run


async def load_test(cfg: dict, service, policy: str, queries, run_dir: Path, tag: str, *, clients: int | None = None,
                    rate_qps: float | None = None, warmup_s: float, duration_s: float) -> dict:
    """One load run against the in-process service, or the HTTP API when service.url is set.
    Writes the per-request samples and the GPU time series for the run."""
    url, aclose = cfg["service"].get("url"), None
    if url:
        send, aclose = over_http(url, policy)
    else:
        send = in_process(service, policy)
    with GPUSampler() as gpu:
        if rate_qps is not None:
            level, samples = await open_loop(send, queries, rate_qps, warmup_s, duration_s)
        else:
            level, samples = await closed_loop(send, queries, clients, warmup_s, duration_s)
    if aclose:
        await aclose()
    level.update(gpu.summary())
    gpu.write(run_dir / f"gpu_{tag}.csv")
    write_jsonl(run_dir / f"requests_{tag}.jsonl", samples)
    if not cfg.get("mock"):
        dump_vllm_metrics(cfg["llm"]["base_url"], run_dir / f"vllm_metrics_{tag}.txt")
    return level
