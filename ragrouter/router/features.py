"""Query features (P6.5): length, named-entity count, question word, and cue words for
comparison, aggregation and corpus-wide scope. Shared by the heuristic and learned routers.

Text features are computed on lowercased text with the trailing "?" removed.
Natural Questions is all lowercase with no question mark, so raw casing and
punctuation would identify the dataset rather than the kind of question.
(BGE-small is an uncased model, so the query embedding ignores casing too.)
"""
from __future__ import annotations

import re

import numpy as np

COMPARISON = ("both", "either", "same", "older", "younger", "earlier", "later", "before", "after", "than",
              "between", "compared", "versus", "more", "less", "first", "last", "larger", "smaller")
AGGREGATION = ("how many", "how much", "total", "list", "most", "average", "each", "every", "number of", "all")
SCOPE = ("overall", "themes", "trends", "across", "in general", "common", "patterns", "overview",
         "collection", "corpus", "dataset", "recurring", "main topics", "summarize", "summarise", "broadly")
RELATIVE = ("that", "which", "who", "whose", "where")
WH = ("who", "what", "when", "where", "which", "why", "how")
NAMES = ["n_words", "n_chars", "n_entities", "n_commas", "n_comparison", "n_aggregation", "n_scope",
         "n_relative", *[f"wh_{w}" for w in WH], "wh_other"]

_CAP_RUN = re.compile(r"[A-Z][\w'’.-]*(?:\s+(?:of|the|de|van|von)\s+[A-Z][\w'’.-]*|\s+[A-Z][\w'’.-]*)*")


def normalize(q: str) -> str:
    return q.lower().strip().rstrip("?").strip()


def _count(cues, padded: str) -> int:
    return sum(len(re.findall(rf"(?<!\w){re.escape(c)}(?!\w)", padded)) for c in cues)


class EntityCounter:
    """Named-entity count. kind="spacy" uses en_core_web_sm's NER (a few ms per query);
    kind="regex" counts capitalised spans (microseconds, but blind on lowercase text)."""

    def __init__(self, kind: str = "spacy"):
        self.kind, self._nlp = kind, None
        if kind == "spacy":
            try:
                import spacy

                self._nlp = spacy.load("en_core_web_sm", disable=["tagger", "parser", "attribute_ruler", "lemmatizer"])
            except (ImportError, OSError) as e:
                raise SystemExit("router.entity_counter is 'spacy' but spaCy or its model is missing. Run\n"
                                 "  pip install spacy && python -m spacy download en_core_web_sm\n"
                                 "or set router.entity_counter: regex") from e
        elif kind != "regex":
            raise ValueError(f"unknown entity counter {kind!r}")

    def __call__(self, question: str) -> int:
        if self._nlp is not None:
            return len(self._nlp(question).ents)
        return sum(1 for m in _CAP_RUN.finditer(question) if not (m.start() == 0 and " " not in m.group(0)))


def handcrafted(question: str, n_entities: int) -> np.ndarray:
    n = normalize(question)
    words = n.split()
    first = words[0] if words else ""
    return np.array([
        len(words), len(n), n_entities, n.count(","),
        _count(COMPARISON, n), _count(AGGREGATION, n), _count(SCOPE, n),
        sum(w in RELATIVE for w in words[1:]),
        *[float(first == w) for w in WH], float(first not in WH),
    ], dtype=np.float64)


def feature_dict(question: str, n_entities: int) -> dict:
    return dict(zip(NAMES, handcrafted(question, n_entities)))
