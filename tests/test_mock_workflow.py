"""The whole study offline (mock profile): checks the plumbing between every step."""
import json
import os
from pathlib import Path

from ragrouter.cli import main
from ragrouter.data.io import read_jsonl
from ragrouter.records import validate

CONFIGS = str(Path(__file__).parent.parent / "configs")


def test_full_workflow_in_mock_mode(tmp_path):
    os.chdir(tmp_path)

    def run(*args):
        main(["--config-dir", CONFIGS, "--profile", "mock", *args])

    def summary(prefix):
        runs = sorted(d for d in (tmp_path / "results_mock").glob(f"{prefix}-*") if (d / "summary.json").exists())
        return json.loads((runs[-1] / "summary.json").read_text()), runs[-1]

    run("prepare")
    qs = read_jsonl(tmp_path / "data_mock/queries.jsonl")
    assert len({q["qid"] for q in qs}) == len(qs)  # no question appears twice
    share = {s: sum(q["split"] == s for q in qs) / len(qs) for s in ("train", "val", "test")}
    assert abs(share["train"] - 0.6) < 0.01 and abs(share["val"] - 0.2) < 0.01

    run("e1")
    e1, e1_dir = summary("e1")
    graph = {s["slice"]: s for s in e1["by_slice"] if s["pipeline"] == "graph"}
    assert graph["10MB"]["n_builds"] == 3 and graph["10MB"]["mode"] == "from_empty"
    assert graph["100MB"]["mode"] == "incremental"  # cumulative cost of growing 10 -> 30 -> 100
    assert graph["10MB"]["tokens_mean"] < graph["30MB"]["tokens_mean"] < graph["100MB"]["tokens_mean"]
    assert abs(e1["growth_exponent"]["graph"]["tokens"] - 1.0) < 0.05 and graph["100MB"]["entities"] > 0
    builds = read_jsonl(e1_dir / "builds.jsonl")
    assert set(builds[-1]["stages"]) == {"extraction", "merge", "query_keywords"}
    assert (e1_dir / "config.yaml").exists() and "cpu_cores" in json.loads((e1_dir / "env.json").read_text())
    run("scale-gate")

    run("e3")
    e3, e3_dir = summary("e3-100MB")
    f1 = {(t["route"], t["qtype"]): t["f1"]["mean"] for t in e3["table"] if t["source"] == "all" and "f1" in t}
    assert f1[("graph", "multi")] > f1[("vector", "multi")]  # the mock is built to show H2
    assert e3["split"] == "test" and e3["global_graph_win_rate"] > 0.5
    records = read_jsonl(e3_dir / "records.jsonl")
    assert len(records) == 2 * len(qs) and all(validate(r) for r in records[:50])
    g = next(r for r in records if r["route"] == "graph")
    assert g["extra_llm_calls"] == 1 and g["extra_prompt_tokens"] > 0  # keyword-extraction call is counted
    v = next(r for r in read_jsonl(e3_dir / "answers.jsonl") if r["route"] == "vector")
    assert v["extra_llm_calls"] == 0 and v["gold_recall"] in (0.0, 1.0) and v["retrieved_ids"]
    run("e3", "--rescore")
    assert summary("e3-100MB")[0]["rescored_from"] == e3_dir.name
    run("judge-export")

    run("train-router")
    router, router_dir = summary("router-100MB")
    assert router["label_distribution"]["all"]["neither"] > 0 and (router_dir / "neither.jsonl").exists()
    assert router["learned"]["test"]["accuracy"] > 0.5 and len(router["learned"]["val_threshold_curve"]) == 19
    assert set(router["leave_one_dataset_out"]) == {"global", "hotpotqa", "nq"}
    assert json.loads((tmp_path / "models_mock/heuristic.json").read_text()) == router["heuristic"]["params"]

    run("integration-test")
    it, _ = summary("integration-100MB")
    assert it["failures"] == [] and set(it["policies"]) == {"always_vector", "always_graph", "heuristic", "learned", "random"}

    run("e4")
    e4, e4_dir = summary("e4-100MB")
    for name in ("80_15_5", "50_30_20"):
        w = e4["workloads"][name]
        off = w["offline"]
        assert set(off) == {"always_vector", "always_graph", "heuristic", "learned", "oracle", "random"}
        assert off["always_vector"]["pct_graph"] == 0 and off["always_graph"]["pct_graph"] == 100
        assert off["oracle"]["routing"]["accuracy"] == 1.0 and off["always_graph"]["global_not_worse"] == 1.0
        assert abs(off["random"]["pct_graph"] - off["learned"]["pct_graph"]) < 12  # same share, different queries
        assert off["always_vector"]["tokens_per_query"] < off["learned"]["tokens_per_query"] \
            < off["always_graph"]["tokens_per_query"]
        assert off["oracle"]["f1"]["mean"] >= off["learned"]["f1"]["mean"]
        assert off["learned"]["f1"]["ci_low"] <= off["learned"]["f1"]["mean"] <= off["learned"]["f1"]["ci_high"]
        sweep = w["threshold_sweep"]
        assert len(sweep) == 11 and sweep[0]["pct_graph"] >= sweep[-1]["pct_graph"]
        assert "oracle" not in w["online"] and w["online"]["learned"]["p99_mean"] > 0
        assert w["online"]["always_vector"]["p99_mean"] < w["online"]["always_graph"]["p99_mean"]
        assert w["success_criteria"]["3_lower_cost_per_query"] is True
    workload = read_jsonl(tmp_path / "data_mock/workload_80_15_5.jsonl")
    assert len(workload) == 200 and {q["split"] for q in workload} == {"test"}
    assert sum(q["qtype"] == "single" for q in workload) == 160

    run("e2")
    e2, _ = summary("e2-100MB")
    assert len(e2["levels"]) == 6 and all(l["error_rate_mean"] == 0 for l in e2["levels"])
    assert set(e2["max_sustainable"]) == {"always_vector", "always_graph", "learned"}
    run("e2", "--open-loop", "--policies", "always_vector")
    assert summary("e2-100MB")[0]["mode"] == "open"

    run("e5")
    e5, _ = summary("e5-10MB")
    inc = [t for t in e5["table"] if t["pipeline"] == "graph" and t["mode"] == "incremental"]
    full = [t for t in e5["table"] if t["pipeline"] == "graph" and t["mode"] == "full_rebuild"]
    assert [t["fraction"] for t in inc] == [0.01, 0.05, 0.1]
    assert inc[0]["tokens_mean"] < inc[1]["tokens_mean"] < inc[2]["tokens_mean"] < full[0]["tokens_mean"]
    assert inc[0]["update_q_contains_mean"] > 0.5  # new documents are answerable after the update
    assert e5["incremental_stops_being_cheaper_at"]["graph"] is None
    # E5 must not have touched the main indexes
    state = json.loads((tmp_path / "indexes_mock/graph/10MB/mock_state.json").read_text())
    assert not any(i.startswith("u") for i in state["doc_ids"])

    from ragrouter.analysis.usage import gpu_hours
    from ragrouter.config import load_config

    used = gpu_hours(load_config(CONFIGS, "mock"))["total"]
    assert used["indexing_h"] > 0 and used["serving_est_h"] > 0 and used["load_window_h"] > 0
    run("gpu-hours")
    run("plots")
    assert len(list((tmp_path / "results_mock/plots").glob("*.png"))) == 5
