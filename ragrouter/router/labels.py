"""Router labels (P6.2 - P6.4).

Definition of a successful answer -- freeze it before looking at test results:
  short-answer question  F1 >= router.f1_threshold, or the gold answer is contained in the output
  global question        the judge did not prefer the other pipeline's answer

Label = the cheapest pipeline that succeeds:
  both succeed, or only vector succeeds -> "vector"
  only LightRAG succeeds                -> "graph"
  neither succeeds                      -> None (excluded from training, analysed separately)
"""
from __future__ import annotations

from collections import Counter


def succeeded(row: dict, f1_threshold: float) -> bool:
    if row.get("error"):
        return False
    if row["qtype"] == "global":
        return row.get("judge_winner") in (row["route"], "tie")
    return row["f1"] >= f1_threshold or bool(row.get("contains"))


def label(vector_ok: bool, graph_ok: bool) -> str | None:
    if vector_ok:
        return "vector"
    return "graph" if graph_ok else None


def outcome(vector_ok: bool, graph_ok: bool) -> str:
    return {(True, True): "both", (True, False): "vector_only", (False, True): "graph_only",
            (False, False): "neither"}[(vector_ok, graph_ok)]


def label_table(by_qid: dict[str, dict[str, dict]], f1_threshold: float) -> list[dict]:
    """One row per question with a column group per pipeline (the P6.1 table)."""
    rows = []
    for qid, by in sorted(by_qid.items()):
        v, g = by["vector"], by["graph"]
        v_ok, g_ok = succeeded(v, f1_threshold), succeeded(g, f1_threshold)
        rows.append({"qid": qid, "question": v["question"], "qtype": v["qtype"], "source": v["source"],
                     "split": v["split"], "vector_ok": v_ok, "graph_ok": g_ok,
                     "outcome": outcome(v_ok, g_ok), "label": label(v_ok, g_ok),
                     "f1_vector": v.get("f1"), "f1_graph": g.get("f1"),
                     "tokens_vector": v["tokens"], "tokens_graph": g["tokens"]})
    return rows


def distribution(rows: list[dict]) -> dict:
    """Outcome counts per dataset (P6.4)."""
    out: dict[str, Counter] = {}
    for r in rows:
        out.setdefault(r["source"], Counter())[r["outcome"]] += 1
        out.setdefault("all", Counter())[r["outcome"]] += 1
    return {k: dict(v) for k, v in out.items()}
