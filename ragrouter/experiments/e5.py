"""E5: incremental update against full rebuild (owners C, B). Reduced scope: the 10 MB
slice only, run after E3 and E4, and the first experiment to cut.

Every measurement starts from the same base index, in scratch copies tagged "_e5" so the
main indexes are never modified:
  graph   the scratch directory is restored from a snapshot of the main graph (P3.15)
  vector  the base is built once in a scratch collection; added documents are deleted again

For each update size (1%, 5%, 10% of the base slice, held-out documents):
  incremental  insert the new documents; `repeats` times
  full rebuild index base + new documents from empty
After the first incremental insert, the update questions (P1.11) are asked to confirm the
new documents are usable. Reports the update size at which incremental stops being cheaper
than a rebuild, if that happens within the range.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import finish_run, new_run, slice_name
from ..data.io import load_queries, load_slice, load_update, write_jsonl
from ..eval.metrics import agg, score
from ..pipelines import build_pipelines, graph_dir
from ..pipelines.embedder import build_embedder
from ..records import wall_cost_usd
from ..serving.generator import Generator
from ..serving.llm import build_llm


async def ask_update_questions(pipeline, generator, questions) -> dict:
    if not questions:
        return {}
    scores = []
    for q in questions:
        ret = await pipeline.retrieve(q.question)
        answer, _, _ = await generator.generate(q.question, ret.contexts, "single")
        scores.append(score(answer, q.answers))
    return {"update_q_n": len(scores), "update_q_f1": float(np.mean([s["f1"] for s in scores])),
            "update_q_contains": float(np.mean([s["contains"] for s in scores]))}


async def run(cfg: dict, pipelines=None) -> dict:
    e, d = cfg["experiments"]["e5"], cfg["data"]
    slice_ = slice_name(d["update_base_mb"])
    base = load_slice(cfg, slice_)
    llm, embedder = build_llm(cfg), build_embedder(cfg)
    generator = Generator(llm, cfg)
    questions = load_queries(cfg, file="update_questions.jsonl")
    if not questions:
        print("[E5] no update questions found (run `ragrouter gen-update-questions`); skipping that check")
    run_dir, rows = new_run(cfg, f"e5-{slice_}"), []
    main_graph = Path(graph_dir(cfg, slice_))

    def row(name, frac, rep, mode, s, before, **extra):
        return {"slice": slice_, "pipeline": name, "fraction": frac, "repeat": rep, "mode": mode,
                "n_docs": s.n_docs, "wall_s": s.wall_s, "tokens": s.usage.total, "prompt_tokens": s.usage.prompt,
                "completion_tokens": s.usage.completion, "stages": s.stages,
                "cost_usd": wall_cost_usd(s.wall_s, cfg["cost"]),
                "added_storage_mb": (s.storage_bytes - before) / 1e6, **extra}

    for name, p in build_pipelines(cfg, slice_, llm, embedder, only=pipelines, tag="_e5").items():
        added = None  # documents currently in the scratch index beyond the base

        async def to_base():
            nonlocal added
            if name == "graph":
                if not main_graph.exists():
                    raise SystemExit(f"No graph index at {main_graph}. Run `ragrouter e1` for {slice_} first.")
                await p.restore(main_graph)
            elif added is None:
                await p.build(base)
            else:
                await p.delete_docs([doc.doc_id for doc in added])
            added = []

        for frac in d["update_fractions"]:
            new = load_update(cfg, frac)
            for rep in range(cfg["repeats"]):
                await to_base()
                before = p.storage_bytes()
                s = await p.insert(new)
                added = new
                check = await ask_update_questions(p, generator, questions) if rep == 0 else {}
                rows.append(row(name, frac, rep, "incremental", s, before, **check))
                print(f"[E5] {slice_} {name} +{frac:.0%} incremental: {s.wall_s:.1f} s, {s.usage.total:,} tokens"
                      + (f", update questions answered: {check['update_q_contains']:.0%}" if check else ""), flush=True)
            if e["full_rebuild"]:
                for rep in range(e["full_rebuild_repeats"]):
                    await to_base()
                    before = p.storage_bytes()
                    s = await p.build(base + new)
                    added = new
                    rows.append(row(name, frac, rep, "full_rebuild", s, before))
                    print(f"[E5] {slice_} {name} +{frac:.0%} full rebuild: {s.wall_s:.1f} s, "
                          f"{s.usage.total:,} tokens", flush=True)
            write_jsonl(run_dir / "updates.jsonl", rows)
        await p.close()

    table = []
    for key in dict.fromkeys((r["pipeline"], r["fraction"], r["mode"]) for r in rows):
        rs = [r for r in rows if (r["pipeline"], r["fraction"], r["mode"]) == key]
        table.append({**dict(zip(("pipeline", "fraction", "mode"), key)), "n_runs": len(rs),
                      **agg(rs, ("wall_s", "tokens", "cost_usd", "added_storage_mb", "update_q_f1", "update_q_contains"))})
    crossover = {}
    for name in dict.fromkeys(t["pipeline"] for t in table):
        inc = {t["fraction"]: t["wall_s_mean"] for t in table if t["pipeline"] == name and t["mode"] == "incremental"}
        full = {t["fraction"]: t["wall_s_mean"] for t in table if t["pipeline"] == name and t["mode"] == "full_rebuild"}
        worse = [f for f in sorted(inc) if f in full and inc[f] >= full[f]]
        crossover[name] = worse[0] if worse else None  # None: incremental was cheaper at every size tested
    result = {"slice": slice_, "table": table, "incremental_stops_being_cheaper_at": crossover}
    finish_run(run_dir, result)
    return result
