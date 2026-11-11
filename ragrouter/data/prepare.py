"""Download, sample and slice (Phase 1).

The corpus is built around the questions, because a random Wikipedia slice does
not contain the passages that answer NQ or HotpotQA questions:

  required  the gold documents of every sampled question, plus ALL MultiHop-RAG
            news articles (its questions are about news, not Wikipedia)
  filler    HotpotQA's distractor paragraphs first (hard negatives), then
            Wikipedia articles in dump order

Slice N = required + the shortest filler prefix that reaches N MB, so every
smaller slice is a strict subset of the next and every question is answerable
at every size. If the required documents do not fit the smallest slice, the NQ
and HotpotQA samples are shrunk until they do (P1.7).

Update sets for E5 are Wikipedia articles held out of every slice.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..config import slice_name
from ..types import Doc, Query
from .io import assign_splits, data_dir, update_file, write_jsonl

MB = 1_000_000

# P1.1: the raw data is streamed from the Hugging Face Hub rather than stored. For a fully
# reproducible package, pin each dataset to a commit with load_dataset(..., revision=...)
# and record the revisions here; the checksums in data_info.json cover everything derived.
DATASETS = {"nq": "google-research-datasets/natural_questions (validation)",
            "hotpotqa": "hotpotqa/hotpot_qa, distractor (validation)",
            "multihop_rag": "yixuantt/MultiHopRAG (MultiHopRAG + corpus)",
            "wikipedia": "wikimedia/wikipedia"}


def _id(prefix: str, title: str) -> str:
    return f"{prefix}-{hashlib.sha1(title.encode()).hexdigest()[:12]}"


def _bytes(docs) -> int:
    return sum(d.nbytes for d in docs)


# --------------------------------------------------------------------------- datasets (P1.1, P1.2, P1.4)
def load_nq(n: int, window_tokens: int):
    """Natural Questions, validation split: questions with a short answer. The gold document is
    the answer's Wikipedia page, cut to `window_tokens` tokens around the answer to stay small.
    Streamed in dataset order (the first n usable questions), which is deterministic."""
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/natural_questions", split="validation", streaming=True)
    out = []
    for ex in ds:
        short = ex["annotations"]["short_answers"]  # one entry per annotator
        answers = sorted({t for a in short for t in a["text"]})
        starts = [s for a in short for s in a["start_token"]]
        if not answers or not starts:
            continue
        tok = ex["document"]["tokens"]
        lo = max(0, starts[0] - window_tokens // 2)
        text = " ".join(t for t, html in zip(tok["token"][lo : lo + window_tokens],
                                             tok["is_html"][lo : lo + window_tokens]) if not html)
        doc = Doc(f"nq-{ex['id']}", ex["document"]["title"], text, "nq")
        out.append((Query(f"nq-{ex['id']}", ex["question"]["text"], answers, "single", "nq",
                          gold_doc_ids=[doc.doc_id]), [doc]))
        if len(out) >= n:
            break
    return out


def load_hotpot(n: int, seed: int):
    """HotpotQA, distractor setting, validation split. Gold = the supporting paragraphs;
    the other paragraphs are returned separately as hard-negative filler."""
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation").shuffle(seed=seed)
    out, distractors = [], {}
    for ex in ds.select(range(min(n, len(ds)))):
        support = set(ex["supporting_facts"]["title"])
        gold = []
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            doc = Doc(_id("hp", title), title, "".join(sents), "hotpotqa")
            if title in support:
                gold.append(doc)
            else:
                distractors.setdefault(doc.doc_id, doc)
        out.append((Query(f"hp-{ex['id']}", ex["question"], [ex["answer"]], "multi", "hotpotqa",
                          gold_doc_ids=[d.doc_id for d in gold],
                          meta={"type": ex["type"], "level": ex["level"]}), gold))
    return out, list(distractors.values())


def load_multihop_rag(seed: int, n: int | None):
    """MultiHop-RAG: the answerable queries (null queries dropped) and the news corpus.
    n=None keeps every answerable query and every article."""
    from datasets import load_dataset

    qs = load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG", split="train").shuffle(seed=seed)
    corpus = {a["title"]: Doc(_id("mh", a["title"]), a["title"], a["body"], "multihop_rag")
              for a in load_dataset("yixuantt/MultiHopRAG", "corpus", split="train")}
    queries, needed, dropped = [], set(), 0
    for ex in qs:
        if ex["question_type"] == "null_query":
            continue
        titles = sorted({e["title"] for e in ex["evidence_list"]})
        if not titles or any(t not in corpus for t in titles):
            dropped += 1  # P1.4: keep a question only if every gold document is found
            continue
        needed |= set(titles)
        queries.append(Query(f"mh-{len(queries)}", ex["query"], [ex["answer"]], "multi", "multihop_rag",
                             gold_doc_ids=[corpus[t].doc_id for t in titles], meta={"type": ex["question_type"]}))
        if n and len(queries) >= n:
            break
    docs = list(corpus.values()) if n is None else [corpus[t] for t in sorted(needed)]
    if dropped:
        print(f"MultiHop-RAG: dropped {dropped} questions whose evidence articles are not all in its corpus")
    return queries, docs


def wikipedia(dump: str, skip_titles: set[str], min_chars: int = 500):
    from datasets import load_dataset

    for ex in load_dataset("wikimedia/wikipedia", dump, split="train", streaming=True):
        if ex["title"] not in skip_titles and len(ex["text"]) >= min_chars:
            yield Doc(f"wiki-{ex['id']}", ex["title"], ex["text"], "wikipedia")


def take(stream, nbytes: int) -> list[Doc]:
    out, total = [], 0
    for d in stream:
        if total >= nbytes:
            break
        out.append(d)
        total += d.nbytes
    return out


# --------------------------------------------------------------------------- slices (P1.5 - P1.8)
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_slices(slices: dict[int, list[Doc]], queries: list[Query]) -> None:
    """P1.6 / P1.7, enforced: each smaller slice is a strict subset of the next, and every
    question's gold documents are in every slice (so every question is answerable at every size)."""
    sizes = sorted(slices)
    ids = {mb: {d.doc_id for d in slices[mb]} for mb in sizes}
    for small, big in zip(sizes, sizes[1:]):
        if not ids[small] < ids[big]:
            raise SystemExit(f"slice {small} MB is not a strict subset of slice {big} MB")
    for q in queries:
        if not q.gold_doc_ids:
            raise SystemExit(f"question {q.qid} has no gold documents")
        missing = [g for g in q.gold_doc_ids if g not in ids[sizes[0]]]
        if missing:
            raise SystemExit(f"gold documents {missing} of question {q.qid} are not in the {sizes[0]} MB slice")


def manifest(path: Path, docs: list[Doc]) -> dict:
    by_source: dict[str, int] = {}
    for d in docs:
        by_source[d.source] = by_source.get(d.source, 0) + 1
    return {"file": path.name, "bytes": _bytes(docs), "documents": len(docs),
            "tokens_estimate": _bytes(docs) // 4,  # ~4 bytes per token for English text
            "documents_by_source": by_source, "sha256": sha256(path)}


def write_slices(cfg: dict, required: list[Doc], filler: list[Doc], queries: list[Query]) -> dict:
    out, manifests = data_dir(cfg), {}
    need = _bytes(required)
    slices = {mb: required + take(iter(filler), mb * MB - need) for mb in sorted(cfg["data"]["slices_mb"])}
    check_slices(slices, queries)
    for mb, docs in slices.items():
        # Deterministic order that mixes gold and filler and does not depend on the slice size.
        docs.sort(key=lambda d: hashlib.sha1(d.doc_id.encode()).hexdigest())
        path = out / f"slice_{slice_name(mb)}.jsonl"
        write_jsonl(path, docs)
        manifests[slice_name(mb)] = manifest(path, docs)
        (out / f"manifest_{slice_name(mb)}.json").write_text(json.dumps(manifests[slice_name(mb)], indent=2))
    return manifests


def prepare(cfg: dict) -> dict:
    d, seed, out = cfg["data"], cfg.get("seed", 0), data_dir(cfg)
    smallest = min(d["slices_mb"]) * MB

    nq = load_nq(d["n_nq"], d["nq_window_tokens"])
    hp, hp_distractors = load_hotpot(d["n_hotpot"], seed)
    mh_queries, mh_docs = load_multihop_rag(seed, d.get("n_multihop"))

    # P1.7: shrink the NQ and HotpotQA samples until every gold document fits the smallest slice.
    budget = d["gold_budget"] * smallest
    if _bytes(mh_docs) > budget:
        raise SystemExit(f"MultiHop-RAG articles alone take {_bytes(mh_docs) / MB:.1f} MB; "
                         f"the smallest slice must be larger or data.n_multihop must be set.")

    def required_docs():
        docs = {doc.doc_id: doc for _, gold in nq + hp for doc in gold}
        docs.update({doc.doc_id: doc for doc in mh_docs})
        return list(docs.values())

    while _bytes(required_docs()) > budget:
        nq, hp = nq[: int(len(nq) * 0.9)], hp[: int(len(hp) * 0.9)]
    required = required_docs()
    queries = [q for q, _ in nq] + [q for q, _ in hp] + mh_queries
    assign_splits(queries, d["splits"], seed)

    gold_ids = {doc.doc_id for doc in required}
    filler = [doc for doc in hp_distractors if doc.doc_id not in gold_ids]
    wiki = wikipedia(d["wikipedia_dump"], {doc.title for doc in required + filler})
    base_bytes = d["update_base_mb"] * MB
    held_out = take(wiki, int(max(d["update_fractions"]) * base_bytes))  # never enters any slice
    filler += take(wiki, max(d["slices_mb"]) * MB - _bytes(required) - _bytes(filler))

    manifests = write_slices(cfg, required, filler, queries)
    in_slices = {doc.doc_id for doc in required + filler}
    assert not in_slices & {doc.doc_id for doc in held_out}, "update documents overlap a slice"
    files = [out / "queries.jsonl"]
    for frac in d["update_fractions"]:  # P1.11; nested: 1% is a prefix of 5% is a prefix of 10%
        write_jsonl(update_file(cfg, frac), take(iter(held_out), int(frac * base_bytes)))
        files.append(update_file(cfg, frac))
    write_jsonl(out / "queries.jsonl", queries)
    for source in sorted({q.source for q in queries}):  # P1.2: one JSONL per dataset as well
        files.append(out / f"questions_{source}.jsonl")
        write_jsonl(files[-1], [q for q in queries if q.source == source])

    counts: dict[str, dict[str, int]] = {}
    for q in queries:
        counts.setdefault(q.source, {}).setdefault(q.split, 0)
        counts[q.source][q.split] += 1
    info = {"questions": counts, "required_documents": len(required), "required_mb": round(_bytes(required) / MB, 2),
            "requested": {"n_nq": d["n_nq"], "n_hotpot": d["n_hotpot"]},
            "kept": {"n_nq": len(nq), "n_hotpot": len(hp), "n_multihop": len(mh_queries)},
            "slices": manifests, "checksums": {f.name: sha256(f) for f in files},
            "dataset_sources": DATASETS, "update_base": slice_name(d["update_base_mb"]),
            "update_fractions": d["update_fractions"]}
    (out / "data_info.json").write_text(json.dumps(info, indent=2))
    (out / "DATA_CARD.md").write_text(data_card(cfg, info))
    return info


def data_card(cfg: dict, info: dict) -> str:
    """P1.13: short data card, regenerated on every prepare."""
    d = cfg["data"]
    lines = [
        "# Data card", "",
        "## Sources",
        "- Natural Questions, validation split (single-hop): questions with a short answer; gold document is the "
        f"answer's Wikipedia page cut to a {d['nq_window_tokens']}-token window around the answer.",
        "- HotpotQA, distractor setting, validation split (multi-hop): gold documents are the supporting "
        "paragraphs; the distractor paragraphs are used as filler.",
        "- MultiHop-RAG (multi-hop): answerable queries; its news corpus is in every slice.",
        f"- Wikipedia dump {d['wikipedia_dump']}: filler articles in dump order, and the E5 update sets.",
        "- Global questions: generated by the LLM with the GraphRAG persona/task/question method, then "
        "reviewed by hand (`gen-global`, `freeze-global`).", "",
        "## Sampling",
        f"- Seed {cfg.get('seed', 0)}. Requested {info['requested']}, kept {info['kept']} "
        f"(samples are shrunk until all gold documents fit {d['gold_budget']:.0%} of the smallest slice).",
        f"- Router split {d['splits']}, stratified by dataset.",
        f"- Questions per dataset and split: {json.dumps(info['questions'])}", "",
        "## Slices", "| slice | documents | MB | sha256 |", "|---|---|---|---|",
        *[f"| {n} | {m['documents']} | {m['bytes'] / MB:.1f} | {m['sha256'][:16]}… |" for n, m in info["slices"].items()],
        "", "Each smaller slice is a strict subset of the next.", "",
        "## Known gaps",
        "- NQ gold pages are windows, not full articles; the filler may contain other versions of related pages.",
        "- MultiHop-RAG is news, so the corpus is not purely Wikipedia.",
        "- Token counts in manifests are estimates (bytes / 4).",
        "- NQ questions are lowercase with no question mark; HotpotQA and MultiHop-RAG are not.", ""]
    return "\n".join(lines)
