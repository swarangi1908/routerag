"""ragrouter [--profile toy|mock] [--config-dir configs] [--set key=value ...] <command>

Data (Phase 1)
  prepare               download, sample, split; build nested slices, manifests, update sets, data card
  gen-global            generate candidate global questions (then review them by hand)
  freeze-global         add the reviewed global questions to the question set
  gen-update-questions  questions answerable only from the E5 update documents

Setup checks
  bench-llm             raw vLLM throughput at 1/8/32/64 requests, and the cost model's token rates
  smoke                 a few questions through both routes, to eyeball answers and scores
  integration-test      50 mixed questions through every policy; fails unless every record is complete
  validate-log FILE     check a records.jsonl against the log schema

Experiments
  e1                    indexing scalability; builds the indexes everything else uses
  scale-gate            project larger graph builds from the latest e1 and apply the GPU-budget rule
  e3                    quality and cost by query type, both routes, every question
  ragas                 RAGAS faithfulness on a sample of e3's answers (optional dependency)
  judge-export          blinded sheet of global-question pairs for hand labelling
  judge-agreement FILE  agreement between the filled sheet and the judge
  train-router          labels from e3; tune the heuristic, train and calibrate the learned router
  e4                    routing policies under both workloads: offline replay and online load
  e2                    serving scalability
  e5                    incremental update against full rebuild
  plots                 regenerate every figure from the results folders
  gpu-hours             total GPU time used so far, added up from the results folders

--profile toy   1 MB walking skeleton against the real services.
--profile mock  everything simulated and offline; numbers are meaningless.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .config import latest_run, load_config, load_summary, reference_slice


def _ints(s):
    return [int(x) for x in s.split(",")] if s else None


def _names(s):
    return s.split(",") if s else None


async def smoke(cfg: dict, slice_mb, n: int) -> None:
    from .data.io import load_queries
    from .eval.metrics import score
    from .serving.service import build_service

    slice_ = reference_slice(cfg, slice_mb or min(cfg["data"]["slices_mb"]))
    qs = load_queries(cfg)
    picked = [q for t in ("single", "multi", "global") for q in [q for q in qs if q.qtype == t][:n]]
    svc = await build_service(cfg, slice_, ["always_vector", "always_graph"], "smoke")
    for q in picked:
        for policy in svc.policies:
            r = await svc.query(q.question, policy, q.qid, q.qtype)
            s = score(r["answer"], q.answers) if q.answers else {}
            print(f"[{r['route']}/{q.qtype}] {q.question}\n    -> {r['answer']!r}   gold: {q.answers[:2]}   "
                  f"{'F1=%.2f  ' % s['f1'] if s else ''}{r['total_s']:.2f} s, "
                  f"{r['prompt_tokens'] + r['extra_prompt_tokens']} prompt tokens"
                  + (f"   ERROR: {r['error']}" if r["error"] else ""))
    await svc.close()


async def integration_test(cfg: dict, slice_mb, n: int = 50) -> None:
    """P4.10: n mixed questions through each policy; every request must return an answer
    and a complete, valid log record."""
    from .config import finish_run, new_run
    from .data.io import load_queries, read_jsonl, sample_mix
    from .records import validate
    from .router.policies import model_paths
    from .serving.service import build_service

    slice_ = reference_slice(cfg, slice_mb)
    names = ["always_vector", "always_graph", "heuristic"]
    if model_paths(cfg)[0].exists():
        names += ["learned", "random"]
    else:
        print("no trained router yet: testing the static and heuristic policies only")
    queries = sample_mix(load_queries(cfg, "test"), {"single": 0.5, "multi": 0.3, "global": 0.2}, n, cfg.get("seed", 0))
    run_dir = new_run(cfg, f"integration-{slice_}")
    svc = await build_service(cfg, slice_, names, run_dir.name, run_dir / "records.jsonl")
    summary, failures = {}, []
    for name in names:
        recs = await asyncio.gather(*(svc.query(q.question, name, q.qid, q.qtype) for q in queries))
        bad = [r for r in recs if r["error"] or not r["answer"]]
        failures += [f"{name}/{r['qid']}: {r['error'] or 'empty answer'}" for r in bad]
        summary[name] = {"n": len(recs), "failed": len(bad),
                         "pct_graph": 100 * sum(r["route"] == "graph" for r in recs) / len(recs)}
        print(f"  {name:14s} {len(recs) - len(bad)}/{len(recs)} ok, {summary[name]['pct_graph']:.0f}% to graph")
    await svc.close()
    logged = read_jsonl(run_dir / "records.jsonl")
    for r in logged:
        validate(r)
    if len(logged) != len(names) * len(queries):
        failures.append(f"expected {len(names) * len(queries)} log records, found {len(logged)}")
    finish_run(run_dir, {"slice": slice_, "policies": summary, "failures": failures})
    if failures:
        raise SystemExit("integration test FAILED:\n  " + "\n  ".join(failures[:20]))
    print("integration test passed")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="ragrouter", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", default="configs")
    ap.add_argument("--profile", choices=["toy", "mock"])
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    sub = ap.add_subparsers(dest="cmd", required=True)

    INT, FLAG = ("--slice", "--limit", "-n"), ("--resume", "--offline", "--open-loop", "--rescore")

    def cmd(name, *flags, positional=None):
        p = sub.add_parser(name)
        if positional:
            p.add_argument(positional)
        for f in flags:
            if f in INT:
                p.add_argument(f, type=int)
            elif f in FLAG:
                p.add_argument(f, action="store_true")
            else:
                p.add_argument(f)

    for name in ("prepare", "gen-global", "freeze-global", "gen-update-questions", "bench-llm", "scale-gate", "plots",
                 "gpu-hours"):
        cmd(name)
    cmd("integration-test", "--slice", "-n")
    cmd("smoke", "--slice", "-n")
    cmd("validate-log", positional="file")
    cmd("e1", "--slices", "--pipelines", "--resume", "--workers")
    cmd("e3", "--slice", "--splits", "--limit", "--rescore")
    cmd("ragas", "--slice", "-n")
    cmd("judge-export", "--slice", "-n")
    cmd("judge-agreement", positional="file")
    cmd("train-router", "--slice")
    cmd("e4", "--slice", "--offline")
    cmd("e2", "--slice", "--policies", "--clients", "--open-loop")
    cmd("e5", "--pipelines")

    a = ap.parse_args(argv)
    cfg = load_config(a.config_dir, a.profile, a.set)
    show = lambda obj: print(json.dumps(obj, indent=2, default=str))  # noqa: E731

    if a.cmd == "prepare":
        if cfg.get("mock"):
            from .data.synthetic import prepare_synthetic as prepare
        else:
            from .data.prepare import prepare
        show(prepare(cfg))
    elif a.cmd in ("gen-global", "freeze-global", "gen-update-questions"):
        from .data import questions
        from .serving.llm import build_llm

        if a.cmd == "gen-global":
            asyncio.run(questions.generate_global(cfg, build_llm(cfg)))
        elif a.cmd == "freeze-global":
            print(f"added {questions.freeze_global(cfg)} global questions")
        else:
            print(f"wrote {asyncio.run(questions.generate_update_questions(cfg, build_llm(cfg)))} update questions")
    elif a.cmd == "bench-llm":
        from .config import finish_run, new_run
        from .serving.bench import bench
        from .serving.llm import build_llm

        result = asyncio.run(bench(build_llm(cfg)))
        finish_run(new_run(cfg, "bench-llm"), result)
        show(result)
        print("Paste cost_model's two rates under `cost:` in configs/base.yaml.")
    elif a.cmd == "smoke":
        asyncio.run(smoke(cfg, a.slice, a.n or 2))
    elif a.cmd == "integration-test":
        asyncio.run(integration_test(cfg, a.slice, a.n or 50))
    elif a.cmd == "gpu-hours":
        from .analysis.usage import gpu_hours

        show(gpu_hours(cfg))
    elif a.cmd == "validate-log":
        from .data.io import read_jsonl
        from .records import validate

        rows = read_jsonl(a.file)
        for i, r in enumerate(rows, 1):
            try:
                validate(r)
            except ValueError as e:
                raise SystemExit(f"{a.file}:{i}: {e}")
        print(f"{len(rows)} records valid")
    elif a.cmd == "e1":
        from .experiments import e1

        asyncio.run(e1.run(cfg, _ints(a.slices), _names(a.pipelines), a.resume, _ints(a.workers)))
    elif a.cmd == "scale-gate":
        from .experiments.e1 import scale_gate

        show(scale_gate(cfg, load_summary(latest_run(cfg, "e1"))))
    elif a.cmd == "e3":
        from .experiments import e3

        if a.rescore:
            e3.rescore(cfg, a.slice)
        else:
            asyncio.run(e3.run(cfg, a.slice, _names(a.splits), a.limit))
    elif a.cmd == "ragas":
        from .experiments import e3

        show(e3.ragas(cfg, a.slice, a.n or 100))
    elif a.cmd == "judge-export":
        from .data.io import read_jsonl
        from .eval.judge import export_for_labelling

        run = latest_run(cfg, f"e3-{reference_slice(cfg, a.slice)}")
        out = Path(cfg["paths"]["results_dir"]) / f"judge_labelling_{run.name}.csv"
        n = export_for_labelling(read_jsonl(run / "judge_pairs.jsonl"), out, out.with_suffix(".key.json"),
                                 a.n or 40, cfg.get("seed", 0))
        print(f"wrote {n} pairs to {out}. Fill the `human` column with X, Y or tie, then run\n"
              f"  ragrouter judge-agreement {out}")
    elif a.cmd == "judge-agreement":
        from .eval.judge import agreement

        show(agreement(a.file, Path(a.file).with_suffix(".key.json")))
    elif a.cmd == "train-router":
        from .experiments import train_router

        train_router.run(cfg, a.slice)
    elif a.cmd == "e4":
        from .experiments import e4

        asyncio.run(e4.run(cfg, a.slice, online=False if a.offline else None))
    elif a.cmd == "e2":
        from .experiments import e2

        asyncio.run(e2.run(cfg, a.slice, _names(a.policies), _ints(a.clients), a.open_loop))
    elif a.cmd == "e5":
        from .experiments import e5

        asyncio.run(e5.run(cfg, _names(a.pipelines)))
    elif a.cmd == "plots":
        from .analysis.plots import make_all

        make_all(cfg)


if __name__ == "__main__":
    main()
