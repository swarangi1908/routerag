"""Shared BGE-small embedder (P2.2): one object serves the vector pipeline, LightRAG
and the learned router. Runs on CPU; the GPU belongs to the LLM."""
from __future__ import annotations

import asyncio
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# BGE v1.5 expects this instruction on queries, and nothing on documents.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", device: str = "cpu", batch_size: int = 64,
                 threads: int = 1):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()  # 384
        self.max_tokens = self.model.max_seq_length  # 512
        self.tokenizer = self.model.tokenizer
        self.batch_size = batch_size
        # torch parallelises inside encode(); a small pool stops concurrent requests oversubscribing cores
        self._pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="embed")

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query:
            texts = [QUERY_PREFIX + t for t in texts]
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

    async def aencode(self, texts, is_query: bool = False) -> np.ndarray:
        return await asyncio.get_running_loop().run_in_executor(self._pool, self.encode, list(texts), is_query)

    async def embed_query(self, question: str) -> np.ndarray:
        return (await self.aencode([question], is_query=True))[0]


class HashEmbedder:
    """Deterministic bag-of-words embedder for the mock profile and tests."""

    tokenizer = None
    max_tokens = 512

    def __init__(self, dim: int = 64):
        self.dim = dim

    def encode(self, texts, is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, zlib.crc32(w.encode()) % self.dim] += 1.0
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    async def aencode(self, texts, is_query: bool = False) -> np.ndarray:
        return self.encode(list(texts), is_query)

    async def embed_query(self, question: str) -> np.ndarray:
        return self.encode([question], True)[0]


def build_embedder(cfg: dict):
    if cfg.get("mock"):
        return HashEmbedder()
    e = cfg["embedding"]
    return Embedder(e["model"], e.get("device", "cpu"), e.get("batch_size", 64), e.get("threads", 1))
