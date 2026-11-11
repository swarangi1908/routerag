"""Router labels and training (Phase 6), from the latest E3 run on the reference slice.

Writes the label table and class counts to the run folder, the tuned heuristic
thresholds to models/heuristic.json and the learned router to models/router.joblib.
"""
from __future__ import annotations

import json

import numpy as np

from ..config import finish_run, new_run, reference_slice
from ..data.io import write_jsonl
from ..pipelines.embedder import build_embedder
from ..router import train as T
from ..router.features import EntityCounter
from ..router.labels import distribution, label_table
from ..router.policies import Heuristic, feature_dict, model_paths
from .common import load_e3_answers

GRID = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]


def run(cfg: dict, slice_mb=None) -> dict:
    import joblib

    slice_ = reference_slice(cfg, slice_mb)
    answers, e3_run = load_e3_answers(cfg, slice_)
    table = label_table(answers, cfg["router"]["f1_threshold"])
    run_dir = new_run(cfg, f"router-{slice_}")
    write_jsonl(run_dir / "labels.jsonl", table)
    write_jsonl(run_dir / "neither.jsonl", [r for r in table if r["label"] is None])  # for the error analysis

    counter = EntityCounter(cfg["router"]["entity_counter"])
    rows = [r for r in table if r["label"]]
    X = T.featurize([r["question"] for r in rows], build_embedder(cfg), counter)
    y = T.y_of(rows)
    idx = {s: [i for i, r in enumerate(rows) if r["split"] == s] for s in ("train", "val", "test")}
    part = lambda s: [rows[i] for i in idx[s]]  # noqa: E731

    # Heuristic: thresholds tuned on validation only.
    params, h_report = T.tune_heuristic(part("val"), counter, cfg["router"]["heuristic"])
    heuristic = Heuristic(counter, **params)
    h_pred = lambda rs: [heuristic.decide(feature_dict(r["question"], counter(r["question"]))) == "graph" for r in rs]  # noqa: E731

    # Learned: fit on train; select, calibrate and choose the threshold on validation.
    model, kind, candidates = T.fit_and_select(X[idx["train"]], y[idx["train"]], X[idx["val"]], y[idx["val"]],
                                               cfg.get("seed", 0))
    p_val = model.predict_proba(X[idx["val"]])[:, 1] if idx["val"] else np.array([])
    curve = T.threshold_curve(p_val, part("val"), GRID) if idx["val"] else []
    short_val = [r["f1_graph"] for r in part("val") if r["f1_graph"] is not None]
    auto = T.choose_threshold(curve, float(np.mean(short_val)) if short_val else None, cfg["router"]["f1_tolerance"])
    threshold = auto if cfg["router"]["threshold"] == "auto" else float(cfg["router"]["threshold"])

    # Test split: touched once, here.
    p_test = model.predict_proba(X[idx["test"]])[:, 1] if idx["test"] else np.array([])
    report = {
        "slice": slice_, "e3_run": e3_run.name, "f1_threshold": cfg["router"]["f1_threshold"],
        "label_distribution": distribution(table),
        "n_labelled": {s: len(idx[s]) for s in idx},
        "frac_graph": {s: float(y[idx[s]].mean()) if idx[s] else None for s in idx},
        "heuristic": {"params": params, **h_report, "test": T.classification(y[idx["test"]], h_pred(part("test")))},
        "learned": {"model": kind, "candidates": candidates, "threshold": threshold, "threshold_auto": auto,
                    "val_threshold_curve": curve, "test": T.classification(y[idx["test"]], p_test >= threshold)},
        "leave_one_dataset_out": T.leave_one_dataset_out(rows, X, cfg.get("seed", 0)),
    }

    router_path, heuristic_path = model_paths(cfg)
    router_path.parent.mkdir(parents=True, exist_ok=True)
    heuristic_path.write_text(json.dumps(params))
    joblib.dump({"model": model, "kind": kind, "threshold": threshold, "slice": slice_,
                 "graph_share": float((p_val >= threshold).mean()) if len(p_val) else 0.5,
                 "n_features": int(X.shape[1])}, router_path)
    finish_run(run_dir, report)
    print(f"[router] outcomes: {report['label_distribution']['all']}")
    print(f"[router] heuristic {params}: test accuracy {report['heuristic']['test']['accuracy']:.3f}")
    t = report["learned"]["test"]
    print(f"[router] learned ({kind}, threshold {threshold}): test accuracy {t['accuracy']:.3f}, "
          f"graph precision {t['precision_graph']:.3f}, recall {t['recall_graph']:.3f}")
    print(f"[router] saved {router_path} and {heuristic_path}")
    return report
