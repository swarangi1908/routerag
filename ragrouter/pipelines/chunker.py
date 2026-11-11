"""Shared chunker (P2.1): token-based, fixed size and overlap, used by the vector pipeline.

Tokens are counted with the embedder's own tokenizer, so `chunk_tokens` plus a
title stays under the 512 tokens BGE-small can read. LightRAG chunks internally
with its own tokenizer; it is given the same size and overlap (P3.5), so chunk
counts match closely but not exactly -- compare them after the first build.

Chunk IDs are "<doc_id>#<n>" and are identical on every run for a given slice.
"""
from __future__ import annotations


class Chunker:
    def __init__(self, tokenizer=None, chunk_tokens: int = 384, overlap_tokens: int = 48):
        if overlap_tokens >= chunk_tokens:
            raise ValueError("overlap_tokens must be smaller than chunk_tokens")
        self.tokenizer, self.size, self.overlap = tokenizer, chunk_tokens, overlap_tokens

    def _spans(self, text: str) -> list[tuple[int, int]]:
        """Character span of every token."""
        if self.tokenizer is not None:  # a HuggingFace fast tokenizer
            enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                 truncation=False, verbose=False)
            return [tuple(o) for o in enc["offset_mapping"]]
        spans, pos = [], 0  # fallback (mock, tests): whitespace words stand in for tokens
        for w in text.split():
            start = text.index(w, pos)
            spans.append((start, start + len(w)))
            pos = start + len(w)
        return spans

    def split(self, text: str) -> list[str]:
        spans, out = self._spans(text), []
        step = self.size - self.overlap
        for i in range(0, len(spans), step):
            window = spans[i : i + self.size]
            out.append(text[window[0][0] : window[-1][1]])
            if i + self.size >= len(spans):
                break
        return out

    def chunk_doc(self, doc) -> list[tuple[str, str]]:
        """[(chunk_id, text)] with the title prepended to each chunk."""
        return [(f"{doc.doc_id}#{j}", f"{doc.title}\n{c}") for j, c in enumerate(self.split(doc.text))]
