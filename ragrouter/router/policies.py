"""Routing policies. A policy maps a question to "vector" or "graph" (P4.6).

  always_vector  low-cost baseline
  always_graph   high-quality / high-cost baseline (LightRAG)
  heuristic      rules on query length, entity count and question structure
  learned        classifier on the query embedding + heuristic features (main method)
  oracle         the true labels; an upper bound, not deployable
  random         sends the same share of queries to LightRAG as the learned router; a control
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from .features import EntityCounter, feature_dict, handcrafted


class Policy:
    name = "policy"
    needs_embedding = False

    def route(self, question: str, qvec=None, qid: str | None = None) -> str:
        raise NotImplementedError


class Static(Policy):
    def __init__(self, route: str):
        self._route, self.name = route, f"always_{route}"

    def route(self, question, qvec=None, qid=None) -> str:
        return self._route


class Heuristic(Policy):
    """Graph if the question looks corpus-wide or multi-hop, else vector.
    Thresholds are tuned on the validation split only (P6.6)."""

    name = "heuristic"

    def __init__(self, counter: EntityCounter, min_entities: int = 2, long_words: int = 16, min_structure: int = 1):
        self.counter = counter
        self.min_entities, self.long_words, self.min_structure = min_entities, long_words, min_structure

    def decide(self, f: dict) -> str:
        structure = f["n_comparison"] + f["n_aggregation"] + f["n_relative"]
        if f["n_scope"] >= 1:
            return "graph"
        if f["n_entities"] >= self.min_entities and structure >= self.min_structure:
            return "graph"
        if f["n_words"] >= self.long_words and structure >= self.min_structure:
            return "graph"
        return "vector"

    def route(self, question, qvec=None, qid=None) -> str:
        return self.decide(feature_dict(question, self.counter(question)))


class CalibratedModel:
    """A fitted classifier plus Platt scaling of its P(graph), fitted on the validation split."""

    def __init__(self, base, a: float = 1.0, b: float = 0.0):
        self.base, self.a, self.b = base, a, b

    @staticmethod
    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict_proba(self, X) -> np.ndarray:
        z = self.a * self.logit(self.base.predict_proba(X)[:, 1]) + self.b
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])


class Learned(Policy):
    """P(graph needed) >= threshold -> graph. Sweeping the threshold traces the quality-cost curve."""

    name = "learned"
    needs_embedding = True

    def __init__(self, model, threshold: float, counter: EntityCounter):
        self.model, self.threshold, self.counter = model, threshold, counter

    def proba(self, question: str, qvec) -> float:
        x = np.concatenate([np.asarray(qvec, dtype=np.float64), handcrafted(question, self.counter(question))])
        return float(self.model.predict_proba(x[None, :])[0, 1])

    def route(self, question, qvec=None, qid=None) -> str:
        return "graph" if self.proba(question, qvec) >= self.threshold else "vector"


class Oracle(Policy):
    name = "oracle"

    def __init__(self, labels: dict[str, str | None]):
        self.labels = labels

    def route(self, question, qvec=None, qid=None) -> str:
        return self.labels.get(qid) or "vector"  # neither pipeline succeeds -> take the cheap one


class Random(Policy):
    """Routes a fixed share of queries to graph, decided by a hash of the question so the
    choice for a given question is the same in every run."""

    name = "random"

    def __init__(self, p_graph: float, seed: int = 0):
        self.p_graph, self.seed = p_graph, seed

    def route(self, question, qvec=None, qid=None) -> str:
        u = zlib.crc32(f"{self.seed}/{qid or question}".encode()) / 0xFFFFFFFF
        return "graph" if u < self.p_graph else "vector"


def model_paths(cfg: dict) -> tuple[Path, Path]:
    d = Path(cfg["paths"]["model_dir"])
    return d / "router.joblib", d / "heuristic.json"


def build_policies(cfg: dict, names, labels: dict | None = None) -> dict[str, Policy]:
    """Policies by name. `labels` ({qid: label}) is needed by the oracle only."""
    out: dict[str, Policy] = {}
    counter = None
    router_path, heuristic_path = model_paths(cfg)
    blob = None

    def learned_blob():
        nonlocal blob
        if blob is None:
            if not router_path.exists():
                raise SystemExit(f"{router_path} not found. Run `ragrouter train-router` first.")
            import joblib

            blob = joblib.load(router_path)
        return blob

    for name in names:
        if name in ("always_vector", "always_graph"):
            out[name] = Static(name.removeprefix("always_"))
            continue
        if name == "oracle":
            out[name] = Oracle(labels or {})
            continue
        if name == "random":
            out[name] = Random(learned_blob()["graph_share"], cfg.get("seed", 0))
            continue
        counter = counter or EntityCounter(cfg["router"]["entity_counter"])
        if name == "heuristic":
            params = json.loads(heuristic_path.read_text()) if heuristic_path.exists() else cfg["router"]["heuristic"]
            out[name] = Heuristic(counter, **params)
        elif name == "learned":
            b = learned_blob()
            thr = cfg["router"]["threshold"]
            out[name] = Learned(b["model"], b["threshold"] if thr == "auto" else float(thr), counter)
        else:
            raise ValueError(f"unknown policy {name!r}")
    return out
