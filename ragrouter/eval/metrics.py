"""Answer scoring (P5.1) and statistics (P5.7)."""
from __future__ import annotations

import re
import string
from collections import Counter

import numpy as np

_PUNCT = set(string.punctuation)


def normalize_answer(s: str) -> str:
    """SQuAD normalisation: lowercase, drop punctuation and articles, squeeze whitespace."""
    s = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def exact_match(pred: str, golds: list[str]) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds))


def _f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p in ("yes", "no") or g in ("yes", "no"):  # HotpotQA convention: yes/no must match exactly
        return float(p == g)
    pt, gt = p.split(), g.split()
    same = sum((Counter(pt) & Counter(gt)).values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


def f1_score(pred: str, golds: list[str]) -> float:
    """Token F1 against the best-matching gold answer."""
    return max((_f1(pred, g) for g in golds), default=0.0)


def contains_answer(pred: str, golds: list[str]) -> float:
    """1 if a gold answer appears in the output as a run of whole words. A second view of
    correctness for answers that are right but longer than the gold. Yes/no golds need an
    exact match, since "no" appears inside too many other answers."""
    p = normalize_answer(pred)
    for g in map(normalize_answer, golds):
        if not g:
            continue
        if g in ("yes", "no"):
            if p == g:
                return 1.0
        elif f" {g} " in f" {p} ":
            return 1.0
    return 0.0


def score(pred: str, golds: list[str]) -> dict:
    return {"em": exact_match(pred, golds), "f1": f1_score(pred, golds), "contains": contains_answer(pred, golds)}


def gold_recall(retrieved_ids: list[str], gold_doc_ids: list[str]) -> float | None:
    """Share of a question's gold documents among the retrieved chunks' documents (P2.7)."""
    if not gold_doc_ids:
        return None
    docs = {cid.rsplit("#", 1)[0] for cid in retrieved_ids}
    return sum(g in docs for g in gold_doc_ids) / len(gold_doc_ids)


# --------------------------------------------------------------------------- statistics
def percentiles(xs, ps=(50, 95, 99)) -> dict[str, float]:
    if len(xs) == 0:
        return {f"p{p}": float("nan") for p in ps}
    return {f"p{p}": float(np.percentile(np.asarray(xs, float), p)) for p in ps}


def mean_std(xs) -> tuple[float, float]:
    """Mean and sample standard deviation over repetitions."""
    a = np.asarray([x for x in xs if x is not None], float)
    if a.size == 0:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def agg(rows: list[dict], keys) -> dict:
    out = {}
    for k in keys:
        out[f"{k}_mean"], out[f"{k}_std"] = mean_std([r.get(k) for r in rows])
    return out


def bootstrap_ci(xs, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> dict:
    """Mean with a percentile-bootstrap confidence interval (resampling questions)."""
    a = np.asarray([x for x in xs if x is not None], float)
    if a.size == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, a.size, size=(n_boot, a.size))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return {"mean": float(a.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(a.size)}


def growth_exponent(sizes, values) -> float | None:
    """Slope of log(value) against log(size): 1.0 means linear growth with corpus size."""
    pts = [(s, v) for s, v in zip(sizes, values) if s and v and v > 0]
    if len(pts) < 2:
        return None
    x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    return float(np.polyfit(x, y, 1)[0])
