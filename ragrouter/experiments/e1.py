"""E1: indexing scalability against corpus size (owners B, C).

Vector  built from empty at every slice, `vector_repeats` times.
Graph   built from empty at the smallest slice, `graph_repeats` times. Larger slices
        then follow experiments.e1.graph_mode:
          incremental  start from a copy of the previous slice's graph and insert only
                       the new documents; the row reports the cumulative cost since empty.
                       The graphs are needed for E3/E4 anyway, so E1 costs almost nothing extra.
          from_empty   build each larger slice once from empty.
        Say in the report which mode was used and that large graphs were built once.

The indexes left behind are the ones every later experiment queries.
Stretch: `--workers 1,2,4,8` rebuilds the smallest graph with each number of parallel LLM calls.
"""
from __future__ import annotations

import copy

from ..config import finish_run, new_run, slice_name
from ..data.io import load_slice, write_jsonl
from ..eval.metrics import agg, growth_exponent
from ..pipelines import build_pipelines, graph_dir
from ..pipelines.embedder import build_embedder
from ..records import wall_cost_usd
from ..serving.llm import build_llm

METRICS = ("wall_s", "tokens", "prompt_tokens", "completion_tokens", "cost_usd", "storage_mb", "peak_rss_mb")


def row(cfg, slice_, mb, s, repeat, mode, **extra) -> dict:
    return {"slice": slice_, "mb": mb, "pipeline": s.pipeline, "repeat": repeat, "mode": mode,
            "n_docs": s.n_docs, "corpus_mb": s.n_bytes / 1e6, "wall_s": s.wall_s,
            # the GPU is dedicated to graph indexing; the vector build uses no GPU (embedder is on CPU)
            "gpu_s": s.wall_s if s.pipeline == "graph" else 0.0,
            "tokens": s.usage.total, "prompt_tokens": s.usage.prompt, "completion_tokens": s.usage.completion,
            "llm_calls": s.usage.calls, "stages": s.stages, "cost_usd": wall_cost_usd(s.wall_s, cfg["cost"]),
            "storage_mb": s.storage_bytes / 1e6, **s.extra, **extra}


async def run(cfg: dict, slices_mb=None, pipelines=None, resume: bool = False, workers=None) -> dict:
    e = cfg["experiments"]["e1"]
    sizes = sorted(slices_mb or cfg["data"]["slices_mb"])
    names = pipelines or ["vector", "graph"]
    llm, embedder = build_llm(cfg), build_embedder(cfg)
    run_dir, rows = new_run(cfg, "e1"), []

    def log(r):
        rows.append(r)
        write_jsonl(run_dir / "builds.jsonl", rows)  # rewritten after every build: nothing is lost on a crash
        print(f"[E1] {r['slice']} {r['pipeline']} ({r['mode']}, repeat {r['repeat']}): {r['wall_s']:.1f} s, "
              f"{r['tokens']:,} tokens, {r['storage_mb']:.1f} MB", flush=True)

    prev = None
    for mb in sizes:
        slice_, docs = slice_name(mb), load_slice(cfg, slice_name(mb))
        pls = build_pipelines(cfg, slice_, llm, embedder, only=names)
        if "vector" in pls:
            for rep in range(e["vector_repeats"]):
                log(row(cfg, slice_, mb, await pls["vector"].build(docs), rep, "from_empty"))
        if "graph" in pls:
            g = pls["graph"]
            if resume:  # continue whatever is in this slice's working directory
                log(row(cfg, slice_, mb, await g.build(docs, resume=True), 0, "resumed"))
            elif prev is None:
                for rep in range(e["graph_repeats"]):
                    log(row(cfg, slice_, mb, await g.build(docs), rep, "from_empty"))
            elif e["graph_mode"] == "incremental":
                await g.restore(graph_dir(cfg, prev))
                await g.insert(docs)  # skips documents already in the copied graph
                log(row(cfg, slice_, mb, g.total_stats(docs), 0, "incremental", cumulative_from=prev))
            else:
                log(row(cfg, slice_, mb, await g.build(docs), 0, "from_empty"))
        for p in pls.values():
            await p.close()
        prev = slice_

    for w in workers or []:  # stretch: parallel ingestion workers at the smallest slice
        wcfg = copy.deepcopy(cfg)
        wcfg["graph"]["workers"] = w
        slice_ = slice_name(sizes[0])
        g = build_pipelines(wcfg, slice_, llm, embedder, only=["graph"], tag=f"_w{w}")["graph"]
        log(row(cfg, slice_, sizes[0], await g.build(load_slice(cfg, slice_)), 0, "workers", workers=w))
        await g.close()

    summary = {"by_slice": [], "growth_exponent": {}}
    main = [r for r in rows if r["mode"] != "workers"]
    for slice_, name in dict.fromkeys((r["slice"], r["pipeline"]) for r in main):
        rs = [r for r in main if (r["slice"], r["pipeline"]) == (slice_, name)]
        summary["by_slice"].append({"slice": slice_, "mb": rs[0]["mb"], "pipeline": name, "n_builds": len(rs),
                                    "mode": rs[0]["mode"], **agg(rs, METRICS),
                                    **{k: rs[-1].get(k) for k in ("entities", "relations", "chunks")}})
    for name in dict.fromkeys(r["pipeline"] for r in main):
        rs = [s for s in summary["by_slice"] if s["pipeline"] == name]
        summary["growth_exponent"][name] = {
            m: growth_exponent([s["mb"] for s in rs], [s[f"{m}_mean"] for s in rs])
            for m in ("wall_s", "tokens", "storage_mb")}
    summary["workers"] = [{"workers": r["workers"], "wall_s": r["wall_s"]} for r in rows if r["mode"] == "workers"]
    finish_run(run_dir, summary)
    return summary


def scale_gate(cfg: dict, summary: dict, targets_mb=(30, 100, 500)) -> dict:
    """P0.13: project graph build time from the smallest measured slice and apply the rule
    'skip any build projected above gate_fraction of the remaining GPU budget'.
    The projection is linear in corpus size, which is a lower bound if growth is superlinear."""
    graph = sorted((s for s in summary["by_slice"] if s["pipeline"] == "graph"), key=lambda s: s["mb"])
    if not graph:
        raise SystemExit("No graph build in the latest E1 run.")
    base, c = graph[0], cfg["compute"]
    limit_h = c["gpu_hours_remaining"] * c["gate_fraction"]
    out = {"measured": {"slice": base["slice"], "hours": base["wall_s_mean"] / 3600, "tokens": base["tokens_mean"]},
           "limit_hours": limit_h, "projections": []}
    for mb in targets_mb:
        hours = base["wall_s_mean"] / 3600 * mb / base["mb"]
        out["projections"].append({"slice": slice_name(mb), "projected_hours": hours,
                                   "projected_tokens": base["tokens_mean"] * mb / base["mb"],
                                   "verdict": "build" if hours <= limit_h else "skip"})
    ok = [p["slice"] for p in out["projections"] if p["verdict"] == "build"]
    out["ceiling"] = ok[-1] if ok else base["slice"]
    return out
