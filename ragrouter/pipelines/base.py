from __future__ import annotations

import os
import resource
import sys
import time
from abc import ABC, abstractmethod

from ..types import IndexStats, Retrieval, Usage


class Pipeline(ABC):
    """A retrieval architecture: index build, incremental insert, retrieve.
    Answer generation is NOT here -- both routes share serving/generator.py."""

    name: str

    async def open(self) -> None:
        """Attach to an existing index for querying."""

    async def close(self) -> None:
        pass

    @abstractmethod
    async def build(self, docs, resume: bool = False) -> IndexStats:
        """Index `docs` from empty. With resume=True, continue an interrupted build instead."""

    @abstractmethod
    async def insert(self, docs) -> IndexStats:
        """Add `docs` to the existing index (E5's incremental update)."""

    @abstractmethod
    async def retrieve(self, question: str, qvec=None) -> Retrieval:
        """Context for one question. `qvec` is the query embedding if the caller already has it."""

    @abstractmethod
    def storage_bytes(self) -> int: ...

    def _stats(self, docs, wall_s: float, usage: Usage, stages: dict, **extra) -> IndexStats:
        return IndexStats(self.name, len(docs), sum(d.nbytes for d in docs), wall_s, usage,
                          self.storage_bytes(), stages, {"peak_rss_mb": peak_rss_mb(), **extra})


def dir_bytes(path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far (Qdrant's own memory is not included)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1e6 if sys.platform == "darwin" else 1e3)


class Timer:
    """Accumulates seconds per named stage."""

    def __init__(self):
        self.stages: dict[str, float] = {}

    def __call__(self, name: str):
        self._name, self._t0 = name, time.perf_counter()
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stages[self._name] = self.stages.get(self._name, 0.0) + time.perf_counter() - self._t0
