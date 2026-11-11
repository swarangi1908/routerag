"""Pairwise LLM judge for global questions (P5.3 - P5.5).

Criteria are the GraphRAG paper's: comprehensiveness, diversity, empowerment.
Each pair is judged twice with the answer order swapped, and a side wins a
criterion only when both orderings agree (otherwise a tie), which removes the
judge's position bias.

`export_for_labelling` / `agreement` support the hand validation in P5.5.
"""
from __future__ import annotations

import asyncio
import csv
import json
import random
import re

CRITERIA = {
    "comprehensiveness": "How much detail does the answer provide to cover all aspects of the question?",
    "diversity": "How varied and rich is the answer in providing different perspectives and insights?",
    "empowerment": "How well does the answer help the reader understand the topic and make informed judgements?",
}

PROMPT = """You are comparing two answers to the same question on one criterion.

Criterion: {criterion}. {description}

Question: {question}

Answer 1:
{a1}

Answer 2:
{a2}

Which answer is better on this criterion? Reply with JSON only:
{{"winner": 1, "reason": "..."}}   (winner is 1, 2, or 0 for a tie)"""


def _parse(text: str) -> tuple[int, str]:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        w = int(d.get("winner", 0))
    except (ValueError, TypeError):
        d, w = {}, 0
    return (w if w in (1, 2) else 0), str(d.get("reason", ""))[:300]


async def judge_pair(llm, question: str, a: str, b: str) -> dict:
    """{criterion: {"winner": "a" | "b" | "tie", "reason": ...}} for answers a and b."""
    async def ask(crit, first, second):
        prompt = PROMPT.format(criterion=crit, description=CRITERIA[crit], question=question, a1=first, a2=second)
        return _parse(await llm.chat([{"role": "user", "content": prompt}], max_tokens=200))

    out = {}
    for crit in CRITERIA:
        (ab, reason), (ba, _) = await asyncio.gather(ask(crit, a, b), ask(crit, b, a))
        out[crit] = {"winner": "a" if (ab, ba) == (1, 2) else "b" if (ab, ba) == (2, 1) else "tie", "reason": reason}
    return out


async def mock_judge_pair(llm, question: str, a: str, b: str) -> dict:
    w = "tie" if (a == "unknown") == (b == "unknown") else "b" if a == "unknown" else "a"
    return {c: {"winner": w, "reason": "mock"} for c in CRITERIA}


def overall(verdict: dict) -> str:
    """Majority of criteria: "a", "b" or "tie"."""
    a, b = (sum(v["winner"] == s for v in verdict.values()) for s in "ab")
    return "a" if a > b else "b" if b > a else "tie"


def win_rate(outcomes: list[str], side: str) -> float:
    """Share of comparisons won by `side`, ties counting half."""
    if not outcomes:
        return float("nan")
    return sum(1.0 if o == side else 0.5 if o == "tie" else 0.0 for o in outcomes) / len(outcomes)


# --------------------------------------------------------------------------- hand validation (P5.5)
def export_for_labelling(pairs: list[dict], csv_path, key_path, n: int = 40, seed: int = 0) -> int:
    """Write a blinded sheet: answers appear as X and Y in random order, without the judge's
    verdict. Two team members fill the `human` column with X, Y or tie. The key file maps
    X/Y back to pipelines -- do not open it while labelling."""
    rng = random.Random(seed)
    sample = rng.sample(pairs, min(n, len(pairs)))
    key = {}
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "question", "answer_X", "answer_Y", "human"])
        for p in sample:
            flip = rng.random() < 0.5
            x, y = ("graph", "vector") if flip else ("vector", "graph")
            key[p["qid"]] = {"X": x, "Y": y, "judge": p["judge_winner"]}
            w.writerow([p["qid"], p["question"], p[x], p[y], ""])
    with open(key_path, "w") as f:
        json.dump(key, f, indent=2)
    return len(sample)


def agreement(csv_path, key_path) -> dict:
    """Agreement between the filled-in human labels and the judge's overall verdicts."""
    with open(key_path) as f:
        key = json.load(f)
    n = same = 0
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            h = row["human"].strip()
            if not h or row["qid"] not in key:
                continue
            k = key[row["qid"]]
            human = "tie" if h.lower() == "tie" else k.get(h.upper())
            if human is None:
                raise SystemExit(f"human label must be X, Y or tie; got {h!r} for {row['qid']}")
            n += 1
            same += human == k["judge"]
    return {"n_labelled": n, "agreement": same / n if n else float("nan")}
