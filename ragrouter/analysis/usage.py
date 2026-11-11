"""Total GPU time used (P8.9), added up from the results folders.

  indexing  graph builds and updates: wall-clock time, during which the GPU is dedicated (measured)
  serving   every logged request: GPU-seconds estimated from its tokens with the cost model
  load      wall-clock time of load-test windows, during which the GPU is reserved (measured)

Not captured: judge calls, global-question generation, RAGAS, and runs that were killed
before writing their summary. Treat the total as a lower bound.
"""
from __future__ import annotations

from pathlib import Path

from ..data.io import read_jsonl
from ..records import gpu_seconds


def gpu_hours(cfg: dict) -> dict:
    root, rows = Path(cfg["paths"]["results_dir"]), []
    for run in sorted(d for d in root.iterdir() if (d / "summary.json").exists()):
        indexing = serving = load = 0.0
        if (run / "builds.jsonl").exists():
            indexing += sum(r["gpu_s"] for r in read_jsonl(run / "builds.jsonl"))
        if (run / "updates.jsonl").exists():
            indexing += sum(r["wall_s"] for r in read_jsonl(run / "updates.jsonl") if r["pipeline"] == "graph")
        if (run / "records.jsonl").exists():
            serving += sum(gpu_seconds(r, cfg["cost"]) for r in read_jsonl(run / "records.jsonl"))
        for f in run.glob("requests_*.jsonl"):
            reqs = read_jsonl(f)
            if reqs:
                load += max(r["start_s"] + r["latency_s"] for r in reqs)
        if indexing or serving or load:
            rows.append({"run": run.name, "indexing_h": indexing / 3600, "serving_est_h": serving / 3600,
                         "load_window_h": load / 3600})
    total = {k: sum(r[k] for r in rows) for k in ("indexing_h", "serving_est_h", "load_window_h")}
    # Requests made inside a load window are already covered by the window's wall-clock time.
    total["gpu_hours_lower_bound"] = total["indexing_h"] + max(total["serving_est_h"], total["load_window_h"])
    return {"runs": rows, "total": total}
