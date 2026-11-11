"""Plots (P5.14, P8.2). Reads only from results folders, so every figure regenerates
from raw results with `ragrouter plots`. Output: <results_dir>/plots/*.png
"""
from __future__ import annotations

from pathlib import Path

from ..config import latest_run, load_summary

COLOR = {"vector": "#2a78d6", "graph": "#eb6834", "always_vector": "#2a78d6", "always_graph": "#eb6834",
         "heuristic": "#1baf7a", "learned": "#7a3fc4", "oracle": "#555555", "random": "#b0b0b0"}
MARKER = {"learned": "D", "oracle": "*", "random": "x"}


def _runs(cfg, prefix):
    root = Path(cfg["paths"]["results_dir"])
    slices = sorted({d.name.split("-")[1] for d in root.glob(f"{prefix}-*") if (d / "summary.json").exists()})
    return [(s, load_summary(latest_run(cfg, f"{prefix}-{s}"))) for s in slices]


def make_all(cfg: dict) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(cfg["paths"]["results_dir"]) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    made = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        made.append(out / name)
        print(f"wrote {out / name}")

    def axes(n, w=4.4, h=3.6):
        fig, ax = plt.subplots(1, n, figsize=(w * n, h), squeeze=False)
        for a in ax[0]:
            a.grid(alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
        return fig, ax[0]

    # E1: indexing cost against corpus size, log axes
    if (run := latest_run(cfg, "e1", required=False)) is not None:
        e1 = load_summary(run)
        fig, ax = axes(3)
        for a, key, label in zip(ax, ("wall_s", "tokens", "storage_mb"),
                                 ("Indexing time (s)", "LLM tokens", "Index size on disk (MB)")):
            for name in dict.fromkeys(s["pipeline"] for s in e1["by_slice"]):
                rs = sorted((s for s in e1["by_slice"] if s["pipeline"] == name), key=lambda s: s["mb"])
                ys = [s[f"{key}_mean"] for s in rs]
                if not any(ys):
                    continue
                k = e1["growth_exponent"][name][key]
                a.errorbar([s["mb"] for s in rs], ys, yerr=[s[f"{key}_std"] for s in rs], marker="o", capsize=3,
                           color=COLOR[name], label=name + (f" (slope {k:.2f})" if k is not None else ""))
            a.set(xscale="log", yscale="log", xlabel="Corpus size (MB)", ylabel=label)
            a.legend(frameon=False, fontsize=8)
        save(fig, "e1_indexing.png")

    # E2: latency and throughput against load
    for slice_, e2 in _runs(cfg, "e2"):
        key = "rate_qps" if e2["mode"] == "open" else "clients"
        fig, ax = axes(2)
        for a, m, label in zip(ax, ("qps", "p99"), ("Throughput (queries/s)", "p99 latency (s)")):
            for name in dict.fromkeys(l["policy"] for l in e2["levels"]):
                ls = [l for l in e2["levels"] if l["policy"] == name]
                a.errorbar([l[key] for l in ls], [l[f"{m}_mean"] for l in ls], yerr=[l[f"{m}_std"] for l in ls],
                           marker="o", capsize=3, color=COLOR.get(name), label=name)
            a.set_xscale("log", base=2)
            a.set(xlabel="Arrival rate (queries/s)" if key == "rate_qps" else "Concurrent clients", ylabel=label)
        ax[1].axhline(e2["slo"]["p99_s"], color="#888888", ls="--", lw=1, label="p99 limit")
        ax[1].legend(frameon=False, fontsize=8)
        save(fig, f"e2_serving_{slice_}.png")

    # E3: quality by query type, and quality against cost
    for slice_, e3 in _runs(cfg, "e3"):
        rows = [t for t in e3["table"] if t["source"] == "all"]
        short = [t for t in rows if t["qtype"] != "global" and t["f1"]["mean"] is not None]
        fig, ax = axes(2)
        types = list(dict.fromkeys(t["qtype"] for t in short))
        for i, route in enumerate(("vector", "graph")):
            rs = {t["qtype"]: t for t in short if t["route"] == route}
            xs = [j + (i - 0.5) * 0.36 for j, qt in enumerate(types) if qt in rs]
            ys = [rs[qt]["f1"]["mean"] for qt in types if qt in rs]
            err = [[rs[qt]["f1"]["mean"] - rs[qt]["f1"]["ci_low"] for qt in types if qt in rs],
                   [rs[qt]["f1"]["ci_high"] - rs[qt]["f1"]["mean"] for qt in types if qt in rs]]
            ax[0].bar(xs, ys, 0.34, yerr=err, capsize=3, color=COLOR[route], label=route)
        ax[0].set_xticks(range(len(types)), [f"{t}-hop" for t in types])
        ax[0].set(ylabel="F1 (test split, 95% CI)", title=f"Global: graph win rate {e3['global_graph_win_rate']:.2f}")
        ax[0].legend(frameon=False, fontsize=8)
        for t in short:
            ax[1].scatter(t["tokens"], t["f1"]["mean"], color=COLOR[t["route"]], s=50,
                          marker="o" if t["qtype"] == "single" else "s")
            ax[1].annotate(f"{t['route']}, {t['qtype']}", (t["tokens"], t["f1"]["mean"]),
                           textcoords="offset points", xytext=(6, 5), fontsize=8)
        ax[1].set(xscale="log", xlabel="LLM tokens per query", ylabel="F1")
        save(fig, f"e3_quality_cost_{slice_}.png")

    # E4: every policy on the quality-cost curve, with the learned router's threshold sweep
    for slice_, e4 in _runs(cfg, "e4"):
        fig, ax = axes(len(e4["workloads"]), w=4.8)
        for a, (wname, w) in zip(ax, e4["workloads"].items()):
            sweep = [s for s in w["threshold_sweep"] if s["f1"]["mean"] is not None]
            if sweep:
                a.plot([s["tokens_per_query"] for s in sweep], [s["f1"]["mean"] for s in sweep], color=COLOR["learned"],
                       lw=1, alpha=0.6, marker=".", label="learned, threshold sweep")
            for name, r in w["offline"].items():
                if r["f1"]["mean"] is not None:
                    a.scatter(r["tokens_per_query"], r["f1"]["mean"], color=COLOR.get(name, "black"), s=60, zorder=3,
                              marker=MARKER.get(name, "o"), label=name)
            a.set(title=f"workload {wname.replace('_', '/')}", xlabel="LLM tokens per query",
                  ylabel="F1 (single + multi-hop)")
        ax[-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
        save(fig, f"e4_quality_cost_{slice_}.png")

    # E5: incremental update against full rebuild
    for slice_, e5 in _runs(cfg, "e5"):
        fig, ax = axes(2)
        for a, key, label in zip(ax, ("wall_s", "tokens"), ("Time (s)", "LLM tokens")):
            for name in dict.fromkeys(t["pipeline"] for t in e5["table"]):
                for mode, ls in (("incremental", "-"), ("full_rebuild", "--")):
                    ts = sorted((t for t in e5["table"] if (t["pipeline"], t["mode"]) == (name, mode)),
                                key=lambda t: t["fraction"])
                    if ts and any(t[f"{key}_mean"] for t in ts):
                        a.errorbar([100 * t["fraction"] for t in ts], [t[f"{key}_mean"] for t in ts],
                                   yerr=[t[f"{key}_std"] for t in ts], marker="o", capsize=3, ls=ls,
                                   color=COLOR[name], label=f"{name}, {mode.replace('_', ' ')}")
            a.set(yscale="log", xlabel="New documents (% of base slice)", ylabel=label)
        ax[0].legend(frameon=False, fontsize=8)
        save(fig, f"e5_updates_{slice_}.png")
    return made
