"""Qdrant Vector Store.

Real vector database with persistence, metadata filtering, and payload
indexing. Uses in-memory mode by default (no Docker required). Pass
url="http://localhost:6333" for a persistent server. Indexing: HNSW; metric:
cosine similarity.
"""

from __future__ import annotations

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from rag_lab.types import Chunk, Hit


class QdrantStore:
    """Implements `rag_lab.stores.base.VectorStore`."""

    def __init__(
        self,
        dimension: int,
        collection_name: str = "chunks",
        url: str | None = None,
    ):
        self.client = QdrantClient(url=url) if url else QdrantClient(":memory:")
        self.collection_name = collection_name
        self.dimension = dimension

        if self.client.collection_exists(collection_name):
            self.client.delete_collection(collection_name)

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
        )

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        points: list[PointStruct] = []
        offset = self._count()
        for i, (c, emb) in enumerate(zip(chunks, embeddings)):
            payload: dict = {"text": c["text"]}
            payload.update(c.get("metadata", {}))
            points.append(PointStruct(
                id=offset + i,
                vector=emb.tolist() if hasattr(emb, "tolist") else emb,
                payload=payload,
            ))
        self.client.upsert(collection_name=self.collection_name, points=points)

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        section_filter: str | None = None,
        source_filter: str | None = None,
    ) -> list[Hit]:
        query = query_embedding.tolist() if hasattr(query_embedding, "tolist") else query_embedding

        conditions = []
        if section_filter:
            conditions.append(FieldCondition(key="section", match=MatchValue(value=section_filter)))
        if source_filter:
            conditions.append(FieldCondition(key="source", match=MatchValue(value=source_filter)))
        query_filter = Filter(must=conditions) if conditions else None

        hits = self.client.query_points(
            collection_name=self.collection_name,
            query=query,
            limit=k,
            query_filter=query_filter,
        )
        results: list[Hit] = []
        for hit in hits.points:
            results.append({
                "text": hit.payload.get("text", ""),
                "metadata": {k: v for k, v in hit.payload.items() if k != "text"},
                "score": float(hit.score),
            })
        return results

    def _count(self) -> int:
        info = self.client.get_collection(self.collection_name)
        return int(info.points_count)

    @property
    def count(self) -> int:
        return self._count()
