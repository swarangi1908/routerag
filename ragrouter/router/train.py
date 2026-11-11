"""Router training (P6.6 - P6.10, P6.13, P6.14).

Splits are used strictly:
  train  fits the candidate classifiers
  val    tunes the heuristic thresholds, picks one classifier, calibrates it, picks the threshold
  test   is touched once, for the final report
"""
from __future__ import annotations

import itertools

import numpy as np

from .features import feature_dict, handcrafted
from .policies import CalibratedModel, Heuristic


def featurize(questions: list[str], embedder, counter) -> np.ndarray:
    """[BGE-small query embedding | handcrafted features] -- the same vector the API builds per request."""
    emb = np.asarray(embedder.encode(list(questions), is_query=True), dtype=np.float64)
    hand = np.vstack([handcrafted(q, counter(q)) for q in questions])
    return np.hstack([emb, hand])


def y_of(rows) -> np.ndarray:
    return np.array([int(r["label"] == "graph") for r in rows])


def classification(y_true, y_pred) -> dict:
    """Accuracy, plus precision / recall / confusion matrix for the LightRAG ("graph") class."""
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    tp, fp = int((y_true & y_pred).sum()), int((~y_true & y_pred).sum())
    fn, tn = int((y_true & ~y_pred).sum()), int((~y_true & ~y_pred).sum())
    n = max(1, len(y_true))
    recall_v = tn / (tn + fp) if tn + fp else float("nan")
    recall_g = tp / (tp + fn) if tp + fn else float("nan")
    return {"n": len(y_true), "accuracy": (tp + tn) / n,
            "balanced_accuracy": float(np.nanmean([recall_v, recall_g])),
            "precision_graph": tp / (tp + fp) if tp + fp else float("nan"), "recall_graph": recall_g,
            "confusion": {"true_vector": {"pred_vector": tn, "pred_graph": fp},
                          "true_graph": {"pred_vector": fn, "pred_graph": tp}}}


# --------------------------------------------------------------------------- heuristic (P6.6)
def tune_heuristic(val_rows: list[dict], counter, start: dict) -> tuple[dict, dict]:
    """Grid-search the rule thresholds for balanced accuracy on the validation split."""
    feats = [feature_dict(r["question"], counter(r["question"])) for r in val_rows]
    y = y_of(val_rows)
    best, best_score = dict(start), -1.0
    for me, lw, ms in itertools.product((1, 2, 3), (10, 13, 16, 20, 25), (1, 2)):
        h = Heuristic(counter, me, lw, ms)
        score = classification(y, [h.decide(f) == "graph" for f in feats])["balanced_accuracy"]
        if score > best_score + 1e-9:
            best, best_score = {"min_entities": me, "long_words": lw, "min_structure": ms}, score
    return best, {"val_balanced_accuracy": best_score}


# --------------------------------------------------------------------------- learned (P6.7 - P6.9)
def candidates(seed: int) -> dict:
    """Logistic regression first, then gradient boosting. Class weights because most labels are vector."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)),
        "gboost": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.1, max_iter=150,
                                                 class_weight="balanced", random_state=seed),
    }


def fit_and_select(X_tr, y_tr, X_val, y_val, seed: int = 0):
    """Fit every candidate on train, pick the best by validation average precision for the
    graph class, then Platt-calibrate it on validation. Returns (model, name, report)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score

    if len(set(y_tr)) < 2:
        raise SystemExit("Router training needs both labels in the train split, but every labelled question has "
                         f"label {'graph' if y_tr[0] else 'vector'}. Check the E3 results and router.f1_threshold.")
    report, best = {}, None
    for name, model in candidates(seed).items():
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_val)[:, 1]
        both = len(set(y_val)) == 2
        report[name] = {"val_average_precision": float(average_precision_score(y_val, p)) if both else float("nan"),
                        "val_auc": float(roc_auc_score(y_val, p)) if both else float("nan")}
        score = report[name]["val_average_precision"]
        if best is None or (score == score and score > best[2]):
            best = (name, model, score if score == score else -1.0)
    name, model, _ = best
    a, b = 1.0, 0.0
    if len(set(y_val)) == 2:
        z = CalibratedModel.logit(model.predict_proba(X_val)[:, 1]).reshape(-1, 1)
        platt = LogisticRegression(C=1e3, max_iter=1000).fit(z, y_val)
        a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    return CalibratedModel(model, a, b), name, report


def threshold_curve(p: np.ndarray, rows: list[dict], grid) -> list[dict]:
    """Projected short-answer F1, tokens per query and share sent to graph at each threshold (P6.9)."""
    out = []
    for thr in grid:
        to_graph = p >= thr
        short = [(r, g) for r, g in zip(rows, to_graph) if r["f1_vector"] is not None]
        out.append({
            "threshold": float(thr), "pct_graph": 100 * float(to_graph.mean()),
            "f1": float(np.mean([r["f1_graph"] if g else r["f1_vector"] for r, g in short])) if short else None,
            "tokens_per_query": float(np.mean([r["tokens_graph"] if g else r["tokens_vector"]
                                               for r, g in zip(rows, to_graph)]))})
    return out


def choose_threshold(curve: list[dict], f1_always_graph: float | None, tolerance: float) -> float:
    """Cheapest threshold whose projected F1 stays within `tolerance` of always-graph
    (the proposal's first success criterion), judged on validation. Falls back to 0.5."""
    if f1_always_graph is None:
        return 0.5
    ok = [c for c in curve if c["f1"] is not None and c["f1"] >= (1 - tolerance) * f1_always_graph]
    return min(ok, key=lambda c: c["tokens_per_query"])["threshold"] if ok else 0.5


def leave_one_dataset_out(rows, X, seed: int = 0) -> dict:
    """P6.14: train on every dataset but one (train split), test on the held-out one (val + test)."""
    from sklearn.metrics import roc_auc_score

    out = {}
    for source in sorted({r["source"] for r in rows}):
        tr = [i for i, r in enumerate(rows) if r["source"] != source and r["split"] == "train"]
        te = [i for i, r in enumerate(rows) if r["source"] == source and r["split"] != "train"]
        y = y_of(rows)
        if len(set(y[tr])) < 2 or not te:
            out[source] = {"skipped": "needs both labels in training and some held-out questions"}
            continue
        model = candidates(seed)["logreg"].fit(X[tr], y[tr])
        p = model.predict_proba(X[te])[:, 1]
        out[source] = {**classification(y[te], p >= 0.5),
                       "auc": float(roc_auc_score(y[te], p)) if len(set(y[te])) == 2 else float("nan")}
        out[source].pop("confusion")
    return out
