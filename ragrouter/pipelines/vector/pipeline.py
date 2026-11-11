"""Vector RAG (Phase 2): chunk, embed with BGE-small, store in Qdrant, retrieve top-k.

One collection per corpus slice, cosine distance, one fixed HNSW config from the
config file. Deliberately not tuned, so differences between routes come from the
pipeline and not from index settings.

Written against qdrant-client 1.10+ and not yet run against a live server.
Use a Qdrant server; the client's embedded mode does exact search, not HNSW.
"""
from __future__ import annotations

import asyncio
import time
import uuid

from ...types import Retrieval, Usage
from ..base import Pipeline, Timer, dir_bytes
from ..chunker import Chunker


class VectorPipeline(Pipeline):
    name = "vector"

    def __init__(self, cfg: dict, embedder, collection: str):
        from qdrant_client import AsyncQdrantClient

        self.cfg, self.embedder, self.collection = cfg["vector"], embedder, collection
        self.chunker = Chunker(embedder.tokenizer, cfg["chunking"]["chunk_tokens"], cfg["chunking"]["overlap_tokens"])
        self.client = AsyncQdrantClient(url=self.cfg["url"], timeout=self.cfg.get("timeout_s", 120))

    async def close(self) -> None:
        await self.client.close()

    # ---- index build (P2.3 - P2.5)
    async def _create(self) -> None:
        from qdrant_client import models as qm

        h = self.cfg["hnsw"]
        if await self.client.collection_exists(self.collection):
            await self.client.delete_collection(self.collection)
        await self.client.create_collection(
            self.collection,
            vectors_config=qm.VectorParams(size=self.embedder.dim, distance=qm.Distance.COSINE),
            # The two thresholds are lowered from Qdrant's defaults so that the HNSW graph is built
            # and used on the small slices too; by default small collections are brute-forced and
            # the slices would not share one index configuration.
            hnsw_config=qm.HnswConfigDiff(m=h["m"], ef_construct=h["ef_construct"],
                                          full_scan_threshold=h.get("full_scan_threshold_kb", 10)),
            optimizers_config=qm.OptimizersConfigDiff(indexing_threshold=h.get("indexing_threshold_kb", 100)),
        )
        await self.client.create_payload_index(self.collection, "doc_id", qm.PayloadSchemaType.KEYWORD)

    async def _add(self, docs, timer: Timer) -> int:
        from qdrant_client import models as qm

        with timer("chunk_s"):
            chunks = [(cid, text, d.doc_id) for d in docs for cid, text in self.chunker.chunk_doc(d)]
        bs = self.cfg.get("upsert_batch", 256)
        for i in range(0, len(chunks), bs):
            batch = chunks[i : i + bs]
            with timer("embed_s"):
                vecs = await self.embedder.aencode([text for _, text, _ in batch])
            with timer("upload_s"):
                await self.client.upsert(self.collection, wait=True, points=[
                    qm.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, cid)), vector=v.tolist(),
                                   payload={"chunk_id": cid, "doc_id": doc_id, "text": text})
                    for (cid, text, doc_id), v in zip(batch, vecs)])
        with timer("hnsw_s"):  # Qdrant builds HNSW in the background; build time must include it
            await self._wait_green()
        return len(chunks)

    async def build(self, docs, resume: bool = False):
        timer, t0 = Timer(), time.perf_counter()
        await self._create()  # cheap enough that an interrupted build simply starts over
        n = await self._add(docs, timer)
        return self._stats(docs, time.perf_counter() - t0, Usage(), timer.stages, chunks=n)

    async def insert(self, docs):
        """Upsert path for E5 (P2.9): new documents become retrievable without a rebuild."""
        timer, t0 = Timer(), time.perf_counter()
        n = await self._add(docs, timer)
        return self._stats(docs, time.perf_counter() - t0, Usage(), timer.stages, chunks=n)

    async def delete_docs(self, doc_ids: list[str]) -> None:
        """Remove documents again (E5 uses this to return to the base index)."""
        from qdrant_client import models as qm

        for i in range(0, len(doc_ids), 1000):
            flt = qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=doc_ids[i : i + 1000]))])
            await self.client.delete(self.collection, points_selector=qm.FilterSelector(filter=flt), wait=True)
        await self._wait_green()

    async def _wait_green(self, timeout_s: float = 6 * 3600) -> None:
        from qdrant_client import models as qm

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if (await self.client.get_collection(self.collection)).status == qm.CollectionStatus.GREEN:
                return
            await asyncio.sleep(0.5)
        raise TimeoutError(f"Qdrant collection {self.collection} still optimising after {timeout_s} s")

    # ---- retrieve (P2.6)
    async def retrieve(self, question: str, qvec=None) -> Retrieval:
        from qdrant_client import models as qm

        if qvec is None:
            qvec = await self.embedder.embed_query(question)
        res = await self.client.query_points(
            self.collection, query=qvec.tolist(), limit=self.cfg["top_k"], with_payload=True,
            search_params=qm.SearchParams(hnsw_ef=self.cfg["hnsw"]["ef_search"]))
        return Retrieval([p.payload["text"] for p in res.points], [p.payload["chunk_id"] for p in res.points], Usage())

    def storage_bytes(self) -> int:
        """Collection size on disk; needs Qdrant's storage directory to be visible here."""
        root = self.cfg.get("storage_root")
        return dir_bytes(f"{root}/collections/{self.collection}") if root else 0
