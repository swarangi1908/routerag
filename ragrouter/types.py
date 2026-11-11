"""Data types shared across modules."""
from __future__ import annotations

from dataclasses import dataclass, field

ROUTES = ("vector", "graph")


@dataclass
class Doc:
    doc_id: str
    title: str
    text: str
    source: str = "wikipedia"  # wikipedia | nq | hotpotqa | multihop_rag

    @property
    def nbytes(self) -> int:
        return len(self.title.encode()) + len(self.text.encode())


@dataclass
class Query:
    qid: str
    question: str
    answers: list[str]  # empty for global questions (judged pairwise)
    qtype: str  # single | multi | global -- for analysis; never a router input
    source: str  # nq | hotpotqa | multihop_rag | global | update | synthetic
    split: str = "test"  # train | val | test
    gold_doc_ids: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class Usage:
    """LLM token counts as reported by the server."""

    prompt: int = 0
    completion: int = 0
    calls: int = 0

    def add(self, prompt: int, completion: int) -> None:
        self.prompt += prompt
        self.completion += completion
        self.calls += 1

    def __add__(self, o: "Usage") -> "Usage":
        return Usage(self.prompt + o.prompt, self.completion + o.completion, self.calls + o.calls)

    def __sub__(self, o: "Usage") -> "Usage":
        return Usage(self.prompt - o.prompt, self.completion - o.completion, self.calls - o.calls)

    def copy(self) -> "Usage":
        return Usage(self.prompt, self.completion, self.calls)

    @property
    def total(self) -> int:
        return self.prompt + self.completion

    def to_dict(self) -> dict:
        return {"prompt": self.prompt, "completion": self.completion, "calls": self.calls}


@dataclass
class Retrieval:
    contexts: list[str]
    ids: list[str]  # retrieved chunk IDs ("<doc_id>#<n>"); empty for the graph route
    usage: Usage  # LLM calls made while retrieving (LightRAG keyword extraction)


@dataclass
class IndexStats:
    pipeline: str
    n_docs: int
    n_bytes: int
    wall_s: float
    usage: Usage
    storage_bytes: int
    stages: dict = field(default_factory=dict)  # seconds per stage (vector) / tokens per stage (graph)
    extra: dict = field(default_factory=dict)  # chunks, entities, relations, peak memory
