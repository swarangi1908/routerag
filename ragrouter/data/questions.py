"""LLM-generated question sets: global questions (P1.9, P1.10) and E5 update questions (P1.11)."""
from __future__ import annotations

import random
import re

from ..config import slice_name
from ..types import Query
from .io import assign_splits, data_dir, load_queries, load_slice, load_update, write_jsonl

PERSONAS = """Below are titles and excerpts sampled from a document collection.

{excerpts}

List {n} different kinds of people who would want to understand this collection as a whole
(for example an analyst, a journalist, a student). One per line: a short description only."""

TASKS = """A user of a document collection: {persona}

The collection looks like this:
{excerpts}

List {n} tasks this person would want to accomplish using the WHOLE collection. One per line."""

QUESTIONS = """User: {persona}
Task: {task}

The collection looks like this:
{excerpts}

Write {n} questions this user would ask for this task. Each question must need an understanding
of the entire collection (themes, trends, recurring patterns, comparisons across many documents)
and must NOT be answerable from any single document. Do not mention "the excerpts".
One question per line, nothing else."""

UPDATE_QUESTION = """Document title: {title}

{text}

Write one factual question that can be answered ONLY from this document, and its answer
(a few words). The question must name its subject explicitly. Reply in exactly this form:
Q: <question>
A: <answer>"""


def _lines(text: str) -> list[str]:
    out = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip() for line in text.splitlines()]
    return [line for line in out if len(line.split()) >= 2]


async def generate_global(cfg: dict, llm, personas: int = 5, tasks: int = 5, per_task: int = 5) -> int:
    """GraphRAG's method (Edge et al. 2024): personas -> tasks per persona -> questions per task.
    Writes candidates to data/global_candidates.txt for the hand review in P1.10.
    Generated from the smallest slice, which every larger slice contains."""
    docs = load_slice(cfg, slice_name(min(cfg["data"]["slices_mb"])))
    rng = random.Random(cfg.get("seed", 0))

    def excerpts(k=25):
        return "\n".join(f"- {d.title}: {d.text[:250]}" for d in rng.sample(docs, min(k, len(docs))))

    async def ask(prompt, n):
        text = await llm.chat([{"role": "user", "content": prompt}], max_tokens=500, temperature=0.7)
        return _lines(text)[:n]

    questions: list[str] = []
    for persona in await ask(PERSONAS.format(excerpts=excerpts(), n=personas), personas):
        for task in await ask(TASKS.format(persona=persona, excerpts=excerpts(), n=tasks), tasks):
            for q in await ask(QUESTIONS.format(persona=persona, task=task, excerpts=excerpts(), n=per_task),
                               per_task):
                if q.endswith("?") and q not in questions:
                    questions.append(q)
    path = data_dir(cfg) / "global_candidates.txt"
    path.write_text("# Review by hand (P1.10): delete any question one document could answer.\n"
                    "# Then run `ragrouter freeze-global`. Lines starting with # are ignored.\n"
                    + "\n".join(questions) + "\n")
    print(f"wrote {len(questions)} candidates to {path}")
    return len(questions)


def freeze_global(cfg: dict) -> int:
    """Take the reviewed candidates, keep data.n_global of them, assign splits, and add them to
    queries.jsonl. Rebuilds the E4 workloads, which need the global questions."""
    path = data_dir(cfg) / "global_candidates.txt"
    lines = [l.strip() for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]
    random.Random(cfg.get("seed", 0)).shuffle(lines)
    new = [Query(f"global-{i}", q, [], "global", "global") for i, q in enumerate(lines[: cfg["data"]["n_global"]])]
    assign_splits(new, cfg["data"]["splits"], cfg.get("seed", 0))
    write_jsonl(data_dir(cfg) / "queries.jsonl", [q for q in load_queries(cfg) if q.qtype != "global"] + new)
    for f in data_dir(cfg).glob("workload_*.jsonl"):
        f.rename(f.with_suffix(".jsonl.old"))  # rebuilt on next use, now with global questions
    return len(new)


async def generate_update_questions(cfg: dict, llm) -> int:
    """A few questions answerable only from the E5 update documents, to confirm an updated
    index can use them. Drawn from the smallest update set so they apply to every update size."""
    d = cfg["data"]
    docs = load_update(cfg, min(d["update_fractions"]))
    rng = random.Random(cfg.get("seed", 0))
    out = []
    for doc in rng.sample(docs, min(len(docs), 2 * d["n_update_questions"])):
        text = await llm.chat([{"role": "user", "content": UPDATE_QUESTION.format(title=doc.title, text=doc.text[:3000])}],
                              max_tokens=120)
        m = re.search(r"Q:\s*(.+?)\s*\nA:\s*(.+)", text)
        if m and m.group(1).endswith("?"):
            out.append(Query(f"upd-{len(out)}", m.group(1), [m.group(2).strip().rstrip(".")], "single", "update",
                             gold_doc_ids=[doc.doc_id]))
        if len(out) >= d["n_update_questions"]:
            break
    write_jsonl(data_dir(cfg) / "update_questions.jsonl", out)
    return len(out)
