"""E4: routing policies under two workloads (owners E, D) -- tests H3.

Policies: always-vector, always-graph, heuristic, learned, plus oracle and random as references.
Workloads: 80/15/5 and 50/30/20 single/multi-hop/global, built from TEST-split questions only.

offline  Quality and cost, replayed from E3's per-question results: at temperature 0 a
         route's answer to a question does not depend on which policy sent it there.
         Includes the learned router's threshold sweep (its quality-cost curve).
online   Tail latency. Each deployable policy serves the workload under load at one fixed
         client count; queueing behind LightRAG's long prompts on the shared GPU only shows here.

Quality is reported per question type, not blended: F1 for single- and multi-hop; for
global questions, the share of answers the judge did not rank below LightRAG's
(1.0 for always-graph by construction).
"""
from __future__ import annotations

import time

import numpy as np

from ..config import finish_run, new_run, reference_slice
from ..data.io import load_workload, write_jsonl
from ..eval.metrics import agg, bootstrap_ci
from ..pipelines.embedder import build_embedder
from ..router.labels import label_table
from ..router.policies import Learned, Random, build_policies
from ..router.train import classification
from ..serving.service import build_service
from .common import load_e3_answers, load_test

DEPLOYABLE = ("always_vector", "always_graph", "heuristic", "learned", "random")


def replay(policy, queries, qvecs, answers, labels, cfg, n_boot: int) -> tuple[dict, list[dict]]:
    per = []
    for q, qvec in zip(queries, qvecs):
        t0 = time.perf_counter()
        route = policy.route(q.question, qvec, q.qid)
        router_s = time.perf_counter() - t0
        row = answers[q.qid][route]
        per.append({"qid": q.qid, "qtype": q.qtype, "route": route, "router_s": router_s, "label": labels.get(q.qid),
                    "f1": row.get("f1"), "contains": row.get("contains"), "tokens": row["tokens"],
                    "gpu_s": row["gpu_s"], "cost_usd": row["cost_usd"],
                    "global_not_worse": (route == "graph" or row.get("judge_winner") != "graph")
                    if q.qtype == "global" else None})

    def mean(key, keep=lambda p: True):
        xs = [p[key] for p in per if keep(p) and p[key] is not None]
        return float(np.mean(xs)) if xs else None

    labelled = [p for p in per if p["label"]]
    seed = cfg.get("seed", 0)
    return {
        "n": len(per), "pct_graph": 100 * float(np.mean([p["route"] == "graph" for p in per])),
        "routing": classification([p["label"] == "graph" for p in labelled], [p["route"] == "graph" for p in labelled]),
        "f1": bootstrap_ci([p["f1"] for p in per], n_boot, seed),
        "f1_single": bootstrap_ci([p["f1"] for p in per if p["qtype"] == "single"], n_boot, seed),
        "f1_multi": bootstrap_ci([p["f1"] for p in per if p["qtype"] == "multi"], n_boot, seed),
        "contains": mean("contains"), "global_not_worse": mean("global_not_worse"),
        "tokens_per_query": mean("tokens"), "gpu_s_per_query": mean("gpu_s"), "cost_usd_per_query": mean("cost_usd"),
        "router_us": 1e6 * mean("router_s"),
    }, per


def success_criteria(offline: dict, online: dict | None) -> dict:
    """The proposal's five criteria: the learned router against the always-graph baseline."""
    lr, base = offline.get("learned"), offline.get("always_graph")
    if not lr or not base:
        return {}
    out = {}
    for t in ("single", "multi"):
        a, b = lr[f"f1_{t}"]["mean"], base[f"f1_{t}"]["mean"]
        if a is not None and b:
            out[f"1_f1_{t}_within_5pct"] = bool(a >= 0.95 * b)
    if lr["global_not_worse"] is not None:
        out["2_global_not_worse_rate"] = lr["global_not_worse"]  # "comparable" is a judgement: report the rate
    out["3_lower_cost_per_query"] = bool(lr["cost_usd_per_query"] < base["cost_usd_per_query"])
    if online and "learned" in online and "always_graph" in online:
        out["4_lower_p99"] = bool(online["learned"]["p99_mean"] < online["always_graph"]["p99_mean"])
    out["5_routing_cost_us"] = lr["router_us"]
    return out


async def run(cfg: dict, slice_mb=None, online=None) -> dict:
    e = cfg["experiments"]["e4"]
    slice_ = reference_slice(cfg, slice_mb)
    answers, e3_run = load_e3_answers(cfg, slice_)
    # True labels for this slice, from the frozen success definition (used by the oracle and for accuracy).
    labels = {r["qid"]: r["label"] for r in label_table(answers, cfg["router"]["f1_threshold"])}
    online = e["online"] if online is None else online
    names = [n for n in e["policies"] if n != "random"]
    policies = build_policies(cfg, names, labels)
    embedder = build_embedder(cfg)
    run_dir = new_run(cfg, f"e4-{slice_}")
    result = {"slice": slice_, "e3_run": e3_run.name, "workloads": {}}
    svc = None
    if online:
        svc = await build_service(cfg, slice_, [n for n in names if n in DEPLOYABLE], run_dir.name,
                                  run_dir / "records.jsonl", embedder=embedder)

    for wname in cfg["data"]["workloads"]:
        queries = [q for q in load_workload(cfg, wname) if q.qid in answers]
        qvecs = embedder.encode([q.question for q in queries], is_query=True)
        args = (queries, qvecs, answers, labels, cfg, e["bootstrap"])
        offline, per_query = {}, []
        for name, policy in policies.items():
            offline[name], per = replay(policy, *args)
            per_query += [{"workload": wname, "policy": name, **p} for p in per]
        random_policy = None
        if "random" in e["policies"] and "learned" in offline:  # same share to LightRAG as the learned router
            random_policy = Random(offline["learned"]["pct_graph"] / 100, cfg.get("seed", 0))
            offline["random"], per = replay(random_policy, *args)
            per_query += [{"workload": wname, "policy": "random", **p} for p in per]
        sweep = []
        if "learned" in policies:
            base = policies["learned"]
            sweep = [{"threshold": t, **replay(Learned(base.model, t, base.counter), *args)[0]}
                     for t in e["threshold_sweep"]]

        live = None
        if svc:
            if random_policy:
                svc.policies["random"] = random_policy
            live = {}
            for name in [n for n in e["policies"] if n in svc.policies]:
                runs = []
                for rep in range(cfg["repeats"]):
                    await svc.restart()
                    runs.append(await load_test(cfg, svc, name, queries, run_dir, f"{wname}_{name}_r{rep}",
                                                clients=e["clients"], warmup_s=e["warmup_s"], duration_s=e["duration_s"]))
                live[name] = {"clients": e["clients"], "error_rate": float(np.mean([r["error_rate"] for r in runs])),
                              **agg(runs, ("qps", "p50", "p95", "p99"))}
        result["workloads"][wname] = {"mix": cfg["data"]["workloads"][wname], "n": len(queries), "offline": offline,
                                      "threshold_sweep": sweep, "online": live,
                                      "success_criteria": success_criteria(offline, live)}
        write_jsonl(run_dir / f"per_query_{wname}.jsonl", per_query)

        print(f"[E4] {slice_} workload {wname}")
        fmt = lambda x: "  -  " if x is None else f"{x:.3f}"  # noqa: E731
        for name, r in offline.items():
            tail = f"  p99={live[name]['p99_mean']:.3f}s" if live and name in live else ""
            print(f"  {name:14s} F1 single={fmt(r['f1_single']['mean'])} multi={fmt(r['f1_multi']['mean'])} "
                  f"global ok={fmt(r['global_not_worse'])} {r['tokens_per_query']:6.0f} tok/q "
                  f"{r['pct_graph']:5.1f}% graph  acc={fmt(r['routing']['accuracy'])}{tail}")
        print(f"  success criteria: {result['workloads'][wname]['success_criteria']}")

    if svc:
        await svc.close()
    finish_run(run_dir, result)
    return result
