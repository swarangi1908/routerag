"""E2: serving scalability (owner D). Reduced scope: always-vector, always-graph and the
learned router at 1, 8 and 32 clients on the reference slice; 64 and 128 are stretch.

Each point: restart the service, warm up (excluded), measure for a fixed window; repeated
`repeats` times. Records p50/p95/p99, throughput, error rate and GPU utilisation.

Closed loop reports the highest client count that keeps p99 under the limit. The stretch
open-loop mode (`--open-loop`) steps a fixed arrival rate to find maximum sustainable QPS.

With service.url set, load goes to the FastAPI app over HTTP; restart it yourself between runs.
"""
from __future__ import annotations

from ..config import finish_run, new_run, reference_slice
from ..data.io import load_workload
from ..eval.metrics import agg
from ..load.generator import max_sustainable
from ..serving.service import build_service
from .common import load_test

METRICS = ("qps", "p50", "p95", "p99", "error_rate", "gpu_util_mean", "pct_graph")


async def run(cfg: dict, slice_mb=None, policies=None, clients=None, open_loop: bool = False) -> dict:
    e = cfg["experiments"]["e2"]
    slice_ = reference_slice(cfg, slice_mb)
    names = policies or e["policies"]
    queries = load_workload(cfg, e["workload"])
    run_dir = new_run(cfg, f"e2-{slice_}")
    svc = await build_service(cfg, slice_, names, run_dir.name, run_dir / "records.jsonl")
    points = e["open_loop_rates"] if open_loop else (clients or e["clients"])
    key = "rate_qps" if open_loop else "clients"
    runs = []
    for name in names:
        for point in points:
            for rep in range(cfg["repeats"]):
                await svc.restart()
                level = await load_test(cfg, svc, name, queries, run_dir, f"{name}_{key}{point}_r{rep}",
                                        warmup_s=e["warmup_s"], duration_s=e["duration_s"], **{key: point})
                runs.append({"policy": name, "repeat": rep, **level})
                print(f"[E2] {slice_} {name} {key}={point:<4} rep={rep}: {level['qps']:7.2f} qps  "
                      f"p50={level['p50']:.3f}s p99={level['p99']:.3f}s  errors={level['error_rate']:.1%}", flush=True)
    await svc.close()

    levels = []
    for name, point in dict.fromkeys((r["policy"], r[key]) for r in runs):
        rs = [r for r in runs if (r["policy"], r[key]) == (name, point)]
        levels.append({"policy": name, key: point, "n": sum(r["n"] for r in rs), **agg(rs, METRICS)})
    flat = lambda l: {**l, "qps": l["qps_mean"], "p99": l["p99_mean"], "error_rate": l["error_rate_mean"]}  # noqa: E731
    result = {"slice": slice_, "workload": e["workload"], "mode": "open" if open_loop else "closed", "slo": cfg["slo"],
              "levels": levels,
              "max_sustainable": {n: max_sustainable([flat(l) for l in levels if l["policy"] == n], cfg["slo"])
                                  for n in names}}
    finish_run(run_dir, result)
    return result
