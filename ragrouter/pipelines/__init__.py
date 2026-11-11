from __future__ import annotations

from .base import Pipeline


def graph_dir(cfg: dict, slice_: str, tag: str = "") -> str:
    """Path convention (P0.10): <index_dir>/graph/<slice><tag>/"""
    return f"{cfg['paths']['index_dir']}/graph/{slice_}{tag}"


def build_pipelines(cfg: dict, slice_: str, llm, embedder, only=None, tag: str = "") -> dict[str, Pipeline]:
    """Both routes over the indexes of one corpus slice (e.g. "100MB").
    `tag` selects a separate scratch index, so experiments never modify the main ones."""
    names = list(only or ("vector", "graph"))
    if cfg.get("mock"):
        from .mock import MockPipeline

        return {n: MockPipeline(n, f"{cfg['paths']['index_dir']}/{n}/{slice_}{tag}", cfg.get("seed", 0)) for n in names}
    out: dict[str, Pipeline] = {}
    if "vector" in names:
        from .vector.pipeline import VectorPipeline

        out["vector"] = VectorPipeline(cfg, embedder, f"{cfg['vector']['collection_prefix']}_{slice_}{tag}")
    if "graph" in names:
        from .graph.pipeline import GraphPipeline

        out["graph"] = GraphPipeline(cfg, llm, embedder, graph_dir(cfg, slice_, tag))
    return out
