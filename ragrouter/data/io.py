"""JSONL formats and loaders. One document format for every slice: doc_id, title, text, source."""
from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

from ..types import Doc, Query


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r if isinstance(r, dict) else asdict(r), default=str) + "\n")


def read_jsonl(path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def data_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["data_dir"])


def load_slice(cfg: dict, name: str) -> list[Doc]:
    """Corpus slice by name, e.g. "10MB"."""
    return [Doc(**r) for r in read_jsonl(data_dir(cfg) / f"slice_{name}.jsonl")]


def update_file(cfg: dict, fraction: float) -> Path:
    return data_dir(cfg) / f"update_{round(fraction * 100)}pct.jsonl"


def load_update(cfg: dict, fraction: float) -> list[Doc]:
    return [Doc(**r) for r in read_jsonl(update_file(cfg, fraction))]


def load_queries(cfg: dict, split: str | None = None, file: str = "queries.jsonl") -> list[Query]:
    path = data_dir(cfg) / file
    if not path.exists():
        return []
    qs = [Query(**r) for r in read_jsonl(path)]
    return [q for q in qs if split is None or q.split == split]


def assign_splits(queries: list[Query], fractions: dict[str, float], seed: int) -> None:
    """Train/val/test split, stratified by dataset (P1.3). Each question lands in exactly one split."""
    by_source: dict[str, list[Query]] = {}
    for q in queries:
        by_source.setdefault(q.source, []).append(q)
    for source, qs in sorted(by_source.items()):
        qs = sorted(qs, key=lambda q: q.qid)
        random.Random(f"{seed}/{source}").shuffle(qs)
        a = round(len(qs) * fractions["train"])
        b = a + round(len(qs) * fractions["val"])
        for i, q in enumerate(qs):
            q.split = "train" if i < a else "val" if i < b else "test"


def sample_mix(qs: list[Query], mix: dict[str, float], n: int, seed: int) -> list[Query]:
    """n questions in the given single/multi/global proportions, in a fixed shuffled order.
    A type with too few questions is resampled with replacement."""
    rng, out = random.Random(seed), []
    for qtype, frac in mix.items():
        pool, k = sorted((q for q in qs if q.qtype == qtype), key=lambda q: q.qid), round(n * frac)
        if k and not pool:
            print(f"warning: workload wants {k} {qtype} questions but none exist (run gen-global / freeze-global?)")
        elif k:
            out += rng.sample(pool, k) if k <= len(pool) else rng.choices(pool, k=k)
    rng.shuffle(out)
    return out


def load_workload(cfg: dict, name: str) -> list[Query]:
    """E4/E2 workload (P1.12): test-split questions in a fixed order. Built once, then reused."""
    path = data_dir(cfg) / f"workload_{name}.jsonl"
    if not path.exists():
        d = cfg["data"]
        write_jsonl(path, sample_mix(load_queries(cfg, "test"), d["workloads"][name], d["workload_size"],
                                     cfg.get("seed", 0)))
    return [Query(**r) for r in read_jsonl(path)]
