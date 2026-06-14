"""Experiment core: one function that the bench CLI, the eval matrix, and
the Gradio comparison tabs all call. The chunk → embed → index → measure
loop lives here exactly once.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from rag_lab.embed.sentence_transformer import embed_query, embed_texts
from rag_lab.eval.metrics import recall_at_k, reciprocal_rank
from rag_lab.registry import CHUNKERS, DEFAULT_CHUNK_KWARGS, STORE_NAMES, build_store
from rag_lab.stores.base import VectorStore
from rag_lab.types import Chunk, GoldenItem, Hit, Page


@dataclass
class ChunkStats:
    name: str
    count: int
    avg_size: float
    min_size: int
    max_size: int
    std_size: float
    oversized: int
    elapsed_s: float


@dataclass
class ComboResult:
    chunker: str
    store: str
    n_chunks: int
    recall_at_5: float
    mrr: float
    index_ms: float
    query_ms: float


def chunk_pages(chunker_name: str, pages: list[Page], **kwargs) -> tuple[list[Chunk], float]:
    fn = CHUNKERS[chunker_name]
    merged = {**DEFAULT_CHUNK_KWARGS, **kwargs}
    t0 = time.perf_counter()
    chunks = fn(pages, **merged)
    return chunks, time.perf_counter() - t0


def chunk_stats(name: str, chunks: list[Chunk], elapsed_s: float, oversize_factor: float = 1.5) -> ChunkStats:
    sizes = [len(c["text"]) for c in chunks] or [0]
    threshold = DEFAULT_CHUNK_KWARGS["chunk_size"] * oversize_factor
    return ChunkStats(
        name=name,
        count=len(chunks),
        avg_size=float(np.mean(sizes)),
        min_size=int(min(sizes)),
        max_size=int(max(sizes)),
        std_size=float(np.std(sizes)),
        oversized=sum(1 for s in sizes if s > threshold),
        elapsed_s=elapsed_s,
    )


def index_chunks(
    store_name: str,
    chunks: list[Chunk],
    embeddings: np.ndarray,
    collection: str = "lab",
) -> tuple[VectorStore, float]:
    store = build_store(store_name, dim=embeddings.shape[1], collection=collection)
    t0 = time.perf_counter()
    store.add(chunks, embeddings)
    return store, (time.perf_counter() - t0) * 1000.0


def run_combo(
    chunker_name: str,
    store_name: str,
    pages: list[Page],
    golden: list[GoldenItem],
    *,
    k: int = 5,
    chunk_kwargs: dict | None = None,
    collection: str = "lab",
) -> ComboResult:
    chunks, _ = chunk_pages(chunker_name, pages, **(chunk_kwargs or {}))
    if not chunks:
        return ComboResult(chunker_name, store_name, 0, 0.0, 0.0, 0.0, 0.0)

    embeddings = embed_texts([c["text"] for c in chunks])
    store, index_ms = index_chunks(store_name, chunks, embeddings, collection=collection)

    recalls: list[float] = []
    mrrs: list[float] = []
    latencies: list[float] = []
    for item in golden:
        t0 = time.perf_counter()
        qe = embed_query(item["question"])
        hits = store.search(qe, k=k)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        recalls.append(recall_at_k(hits, item["evidence"], k=k))
        mrrs.append(reciprocal_rank(hits, item["evidence"], k=k))

    return ComboResult(
        chunker=chunker_name,
        store=store_name,
        n_chunks=len(chunks),
        recall_at_5=float(np.mean(recalls)),
        mrr=float(np.mean(mrrs)),
        index_ms=index_ms,
        query_ms=float(np.mean(latencies)),
    )


def run_matrix(
    pages: list[Page],
    golden: list[GoldenItem],
    *,
    k: int = 5,
    chunk_kwargs: dict | None = None,
) -> list[ComboResult]:
    results: list[ComboResult] = []
    for cname in CHUNKERS:
        chunks, _ = chunk_pages(cname, pages, **(chunk_kwargs or {}))
        if not chunks:
            continue
        embeddings = embed_texts([c["text"] for c in chunks])
        for sname in STORE_NAMES:
            store, index_ms = index_chunks(sname, chunks, embeddings, collection=f"matrix-{cname}-{sname}")
            recalls: list[float] = []
            mrrs: list[float] = []
            latencies: list[float] = []
            for item in golden:
                t0 = time.perf_counter()
                qe = embed_query(item["question"])
                hits = store.search(qe, k=k)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                recalls.append(recall_at_k(hits, item["evidence"], k=k))
                mrrs.append(reciprocal_rank(hits, item["evidence"], k=k))
            results.append(ComboResult(
                chunker=cname,
                store=sname,
                n_chunks=len(chunks),
                recall_at_5=float(np.mean(recalls)),
                mrr=float(np.mean(mrrs)),
                index_ms=index_ms,
                query_ms=float(np.mean(latencies)),
            ))
    return results


def query_stores(
    pages: list[Page],
    query: str,
    *,
    chunker_name: str = "recursive",
    k: int = 5,
    chunk_kwargs: dict | None = None,
) -> dict[str, tuple[list[Hit], float, float]]:
    """For each store: (top-k hits, index ms, query ms). Used by `bench stores`."""
    chunks, _ = chunk_pages(chunker_name, pages, **(chunk_kwargs or {}))
    embeddings = embed_texts([c["text"] for c in chunks])
    qe = embed_query(query)

    out: dict[str, tuple[list[Hit], float, float]] = {}
    for sname in STORE_NAMES:
        store, index_ms = index_chunks(sname, chunks, embeddings, collection=f"qstores-{sname}")
        t0 = time.perf_counter()
        hits = store.search(qe, k=k)
        query_ms = (time.perf_counter() - t0) * 1000.0
        out[sname] = (hits, index_ms, query_ms)
    return out
