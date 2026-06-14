"""Chroma Vector Store.

Embedded vector DB with persistence + metadata filtering, no separate
server. HNSW backed by hnswlib, cosine space.

Note: Chroma's `query()` returns *distance*, not similarity. The original
score is preserved on each Hit as-is — be aware that lower is better here,
opposite of FAISS/Qdrant. Score-normalization is intentionally out of scope
for this restructure.
"""

from __future__ import annotations

import chromadb
import numpy as np

from rag_lab.types import Chunk, Hit


class ChromaStore:
    """Implements `rag_lab.stores.base.VectorStore`."""

    def __init__(self, collection_name: str = "chunks", persist_dir: str | None = None):
        self.client = (
            chromadb.PersistentClient(path=persist_dir)
            if persist_dir
            else chromadb.EphemeralClient()
        )
        self.collection_name = collection_name

        existing = [c.name for c in self.client.list_collections()]
        if collection_name in existing:
            self.client.delete_collection(collection_name)

        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        offset = self.collection.count()
        ids = [str(offset + i) for i in range(len(chunks))]
        documents = [c["text"] for c in chunks]

        clean_metadatas: list[dict] = []
        for c in chunks:
            m = c.get("metadata", {})
            clean_metadatas.append({
                k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                for k, v in m.items()
            })

        emb_list = [e.tolist() if hasattr(e, "tolist") else e for e in embeddings]

        self.collection.add(
            ids=ids,
            embeddings=emb_list,
            documents=documents,
            metadatas=clean_metadatas,
        )

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        where_filter: dict | None = None,
    ) -> list[Hit]:
        query = query_embedding.tolist() if hasattr(query_embedding, "tolist") else query_embedding
        kwargs: dict = {"query_embeddings": [query], "n_results": k}
        if where_filter:
            kwargs["where"] = where_filter

        results = self.collection.query(**kwargs)
        hits: list[Hit] = []
        for i in range(len(results["ids"][0])):
            hits.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "score": float(results["distances"][0][i]) if results["distances"] else 0.0,
            })
        return hits

    @property
    def count(self) -> int:
        return int(self.collection.count())
