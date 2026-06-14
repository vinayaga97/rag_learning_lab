"""FAISS Vector Store.

Library-level brute-force nearest neighbor search (IndexFlatIP). No server,
no persistence, no metadata filtering. Vectors are L2-normalized so inner
product equals cosine similarity.
"""

from __future__ import annotations

import faiss
import numpy as np

from rag_lab.types import Chunk, Hit


class FaissStore:
    """Implements `rag_lab.stores.base.VectorStore`."""

    def __init__(self, dimension: int):
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[Chunk] = []
        self.dimension = dimension

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        embeddings = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[Hit]:
        query = np.array([query_embedding], dtype="float32")
        faiss.normalize_L2(query)
        scores, indices = self.index.search(query, k)
        results: list[Hit] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append({
                "text": self.chunks[idx]["text"],
                "metadata": dict(self.chunks[idx]["metadata"]),
                "score": float(score),
            })
        return results

    @property
    def count(self) -> int:
        return int(self.index.ntotal)
