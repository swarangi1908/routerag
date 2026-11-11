"""E3: quality and cost by query type (owner E) -- tests H1 and H2.

Every question is answered on both routes through the same service the API uses.
On the reference slice all splits are answered, because this run is also the
router's label table (P6.1); summary tables use the TEST split only.
For other slices pass --splits test.

Outputs in the run folder:
  records.jsonl      raw per-query log records
  answers.jsonl      records + scores (EM, F1, containment, gold recall, judge verdict)
  contexts.jsonl     retrieved contexts (for RAGAS)
  judge_pairs.jsonl  both answers and the judge's per-criterion verdicts for global questions
Answers are stored, so scoring can be redone without the GPU: `ragrouter e3 --rescore`.
"""
from __future__ import annotations

import asyncio

from ..config import finish_run, latest_run, new_run, reference_slice
from ..data.io import load_queries, read_jsonl, write_jsonl
from ..eval import judge as J
from ..eval.metrics import bootstrap_ci, gold_recall, mean_std, percentiles, score
from ..serving.llm import build_llm
from ..serving.service import build_service
from .common import enrich

POLICY_OF = {"vector": "always_vector", "graph": "always_graph"}


def add_scores(row: dict, q) -> dict:
    if q.answers and not row["error"]:
        row.update(score(row["answer"], q.answers))
    elif q.answers:
        row.update(em=0.0, f1=0.0, contains=0.0)
    if row["route"] == "vector":
        row["gold_recall"] = gold_recall(row["retrieved_ids"], q.gold_doc_ids)
    return row


def summarize(rows: list[dict], cfg: dict, n_boot: int) -> dict:
    test = [r for r in rows if r["split"] == "test"]
    table = []
    keys = dict.fromkeys(k for r in test for k in ((r["route"], r["qtype"], "all"), (r["route"], r["qtype"], r["source"])))
    for route, qtype, source in keys:
        rs = [r for r in test if r["route"] == route and r["qtype"] == qtype and source in ("all", r["source"])]
        item = {"route": route, "qtype": qtype, "source": source, "n": len(rs),
                "errors": sum(bool(r["error"]) for r in rs),
                "tokens": mean_std([r["tokens"] for r in rs])[0],
                "extra_llm_tokens": mean_std([r["extra_prompt_tokens"] + r["extra_completion_tokens"] for r in rs])[0],
                "gpu_s": mean_std([r["gpu_s"] for r in rs])[0], "cost_usd": mean_std([r["cost_usd"] for r in rs])[0],
                **{f"latency_{k}": v for k, v in percentiles([r["total_s"] for r in rs], (50, 95)).items()}}
        if qtype != "global":
            item["f1"] = bootstrap_ci([r["f1"] for r in rs], n_boot, cfg.get("seed", 0))
            item["em"] = mean_std([r["em"] for r in rs])[0]
            item["contains"] = mean_std([r["contains"] for r in rs])[0]
            if route == "vector":
                item["gold_recall"] = mean_std([r.get("gold_recall") for r in rs])[0]
        table.append(item)
    judged = {r["qid"]: r for r in test if r["qtype"] == "global" and r["route"] == "graph" and "judge" in r}
    outcomes = [{"vector": "a", "graph": "b", "tie": "tie"}[r["judge_winner"]] for r in judged.values()]
    return {"split": "test", "table": table, "n_global_judged": len(judged),
            "global_graph_win_rate": J.win_rate(outcomes, "b"),
            "global_graph_win_rate_by_criterion": {
                c: J.win_rate([r["judge"][c]["winner"] for r in judged.values()], "b") for c in J.CRITERIA}}


def show(summary: dict) -> None:
    for t in summary["table"]:
        if t["source"] == "all":
            q = (f"F1={t['f1']['mean']:.3f} [{t['f1']['ci_low']:.3f}, {t['f1']['ci_high']:.3f}] EM={t['em']:.3f}"
                 if "f1" in t and t["f1"]["mean"] is not None else "")
            print(f"  {t['route']:7s}{t['qtype']:7s} n={t['n']:<4} {q:44s} {t['tokens']:7.0f} tok/query")
    print(f"  global questions: graph win rate over vector = {summary['global_graph_win_rate']:.2f} "
          f"(n={summary['n_global_judged']})")


async def run(cfg: dict, slice_mb=None, splits=None, limit=None) -> dict:
    e = cfg["experiments"]["e3"]
    slice_ = reference_slice(cfg, slice_mb)
    queries = [q for q in load_queries(cfg) if not splits or q.split in splits][:limit]
    run_dir = new_run(cfg, f"e3-{slice_}")
    llm = build_llm(cfg)
    svc = await build_service(cfg, slice_, list(POLICY_OF.values()), run_dir.name, run_dir / "records.jsonl", llm=llm)
    sem = asyncio.Semaphore(e["concurrency"])

    async def ask(q, policy):
        async with sem:
            return await svc.query(q.question, policy, q.qid, q.qtype, with_contexts=True)

    rows, contexts, answer = [], [], {}
    for route, policy in POLICY_OF.items():
        print(f"[E3] {slice_}: {route} route answering {len(queries)} questions", flush=True)
        results = await asyncio.gather(*(ask(q, policy) for q in queries))
        for q, (rec, ctx) in zip(queries, results):
            rec["route"] = rec["route"] or route  # keep failed requests attributed to their route
            rows.append(add_scores(enrich(rec, q, cfg), q))
            contexts.append({"qid": q.qid, "route": route, "contexts": ctx})
            answer[(q.qid, route)] = rec["answer"]
    await svc.close()

    # Global questions have no gold answer: judge vector (a) against graph (b).
    judge_llm, judge = build_llm(cfg, "judge"), J.mock_judge_pair if cfg.get("mock") else J.judge_pair
    globals_ = [q for q in queries if q.qtype == "global"]
    print(f"[E3] judging {len(globals_)} global questions", flush=True)

    async def judge_one(q):
        async with sem:
            return await judge(judge_llm, q.question, answer[(q.qid, "vector")], answer[(q.qid, "graph")])

    verdicts = dict(zip((q.qid for q in globals_), await asyncio.gather(*(judge_one(q) for q in globals_))))
    winner = {qid: {"a": "vector", "b": "graph", "tie": "tie"}[J.overall(v)] for qid, v in verdicts.items()}
    for r in rows:
        if r["qid"] in verdicts:
            r["judge"], r["judge_winner"] = verdicts[r["qid"]], winner[r["qid"]]

    write_jsonl(run_dir / "answers.jsonl", rows)
    write_jsonl(run_dir / "contexts.jsonl", contexts)
    write_jsonl(run_dir / "judge_pairs.jsonl", [
        {"qid": q.qid, "question": q.question, "split": q.split, "vector": answer[(q.qid, "vector")],
         "graph": answer[(q.qid, "graph")], "judge": verdicts[q.qid], "judge_winner": winner[q.qid]} for q in globals_])
    summary = {"slice": slice_, "n_questions": len(queries), **summarize(rows, cfg, e["bootstrap"])}
    finish_run(run_dir, summary)
    show(summary)
    return summary


def rescore(cfg: dict, slice_mb=None) -> dict:
    """Recompute scores and tables from the stored answers of the latest E3 run (P5.6)."""
    slice_ = reference_slice(cfg, slice_mb)
    src = latest_run(cfg, f"e3-{slice_}")
    queries = {q.qid: q for q in load_queries(cfg)}
    rows = [add_scores(r, queries[r["qid"]]) for r in read_jsonl(src / "answers.jsonl") if r["qid"] in queries]
    run_dir = new_run(cfg, f"e3-{slice_}")
    write_jsonl(run_dir / "answers.jsonl", rows)
    for name in ("contexts.jsonl", "judge_pairs.jsonl", "records.jsonl"):
        if (src / name).exists():
            (run_dir / name).write_bytes((src / name).read_bytes())
    summary = {"slice": slice_, "rescored_from": src.name, "n_questions": len(rows) // 2,
               **summarize(rows, cfg, cfg["experiments"]["e3"]["bootstrap"])}
    finish_run(run_dir, summary)
    show(summary)
    return summary


def ragas(cfg: dict, slice_mb=None, n: int = 100) -> dict:
    """RAGAS faithfulness on a sample of test questions from the latest E3 run."""
    import random

    from ..eval.ragas_eval import faithfulness

    slice_ = reference_slice(cfg, slice_mb)
    src = latest_run(cfg, f"e3-{slice_}")
    ctx = {(c["qid"], c["route"]): c["contexts"] for c in read_jsonl(src / "contexts.jsonl")}
    rows = [r for r in read_jsonl(src / "answers.jsonl") if r["split"] == "test" and r["qtype"] != "global"]
    qids = sorted({r["qid"] for r in rows})
    keep = set(random.Random(cfg.get("seed", 0)).sample(qids, min(n, len(qids))))
    rows = [r for r in rows if r["qid"] in keep]
    scores = faithfulness([{"question": r["question"], "answer": r["answer"],
                            "contexts": ctx[(r["qid"], r["route"])]} for r in rows], cfg)
    run_dir = new_run(cfg, f"ragas-{slice_}")
    write_jsonl(run_dir / "faithfulness.jsonl",
                [{"qid": r["qid"], "route": r["route"], "faithfulness": s} for r, s in zip(rows, scores)])
    out = {"slice": slice_, "from": src.name, "n_questions": len(keep), "faithfulness": {}}
    for route, qtype in dict.fromkeys((r["route"], r["qtype"]) for r in rows):
        xs = [s for r, s in zip(rows, scores) if (r["route"], r["qtype"]) == (route, qtype) and s == s]
        out["faithfulness"][f"{route}/{qtype}"] = mean_std(xs)[0]
    finish_run(run_dir, out)
    return out
