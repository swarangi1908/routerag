"""Made-up data for the mock profile, so the whole workflow can run offline."""
from __future__ import annotations

import random

from ..config import slice_name
from ..serving.llm import mock_answer
from ..types import Doc, Query
from .io import assign_splits, data_dir, update_file, write_jsonl

NAMES = ["Ada Lovelace", "Alan Turing", "Grace Hopper", "Waterloo", "Lake Huron", "Marie Curie",
         "Niagara Falls", "Margaret Atwood", "Ottawa", "Banting House"]
SINGLE = ["when was {a} born", "who founded {a}", "where is {a} located", "what is {a} known for"]
MULTI = ["Which is older, {a} or {b}?", "Were {a} and {b} both founded in the same century?",
         "Who mentored the person that founded {a}, which is near {b}?", "Did {a} open before or after {b}?"]
GLOBAL = ["What are the main themes across the collection?", "Summarize the overall trends in the corpus.",
          "What recurring patterns appear across these biographies?", "Which topics are most common overall?"]


def prepare_synthetic(cfg: dict) -> dict:
    rng, out, d = random.Random(cfg.get("seed", 0)), data_dir(cfg), cfg["data"]
    qs = []
    for i in range(300):
        a, b = rng.sample(NAMES, 2)
        q1 = rng.choice(SINGLE).format(a=a.lower()) + f" {i}"
        qs.append(Query(f"s{i}", q1, [mock_answer(q1)], "single", "nq", gold_doc_ids=["d0"]))
        q2 = rng.choice(MULTI).format(a=a, b=b)[:-1] + f" ({i})?"
        qs.append(Query(f"m{i}", q2, [mock_answer(q2)], "multi", "hotpotqa", gold_doc_ids=["d1"]))
        if i < 100:
            qs.append(Query(f"g{i}", rng.choice(GLOBAL)[:-1] + f" (set {i})?", [], "global", "global"))
    assign_splits(qs, d["splits"], cfg.get("seed", 0))
    write_jsonl(out / "queries.jsonl", qs)
    text = "lorem ipsum dolor sit amet " * 30
    for mb in d["slices_mb"]:
        write_jsonl(out / f"slice_{slice_name(mb)}.jsonl", [Doc(f"d{j}", f"Doc {j}", text) for j in range(12 * mb)])
    base = 12 * d["update_base_mb"]
    for frac in d["update_fractions"]:
        write_jsonl(update_file(cfg, frac), [Doc(f"u{j}", f"New {j}", text) for j in range(max(1, round(frac * base)))])
    write_jsonl(out / "update_questions.jsonl",
                [Query(f"upd-{i}", f"what is new {i} known for", [mock_answer(f"what is new {i} known for")], "single", "update",
                       gold_doc_ids=["u0"]) for i in range(5)])
    return {"synthetic": True, "questions": len(qs)}
