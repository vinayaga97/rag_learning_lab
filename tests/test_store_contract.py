"""Every store implements VectorStore: add → search round-trips, Hit shape correct."""

from __future__ import annotations

import numpy as np
import pytest

from rag_lab.registry import STORE_NAMES, build_store
from rag_lab.stores.base import VectorStore
from rag_lab.types import Chunk

DIM = 8


def _make_corpus() -> tuple[list[Chunk], np.ndarray]:
    rng = np.random.default_rng(0)
    chunks: list[Chunk] = [
        {"text": f"chunk-{i}", "metadata": {"source": "test", "chunker": "test", "page": i}}
        for i in range(5)
    ]
    embeddings = rng.standard_normal((5, DIM)).astype("float32")
    # normalize so cosine and inner product are comparable
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
    return chunks, embeddings


@pytest.mark.parametrize("name", list(STORE_NAMES))
def test_store_protocol_roundtrip(name: str) -> None:
    chunks, embeddings = _make_corpus()
    store = build_store(name, dim=DIM, collection=f"contract-{name}")
    assert isinstance(store, VectorStore), f"{name} fails Protocol check"

    store.add(chunks, embeddings)
    assert store.count == len(chunks)

    hits = store.search(embeddings[0], k=3)
    assert isinstance(hits, list) and len(hits) == 3
    for h in hits:
        assert isinstance(h["text"], str)
        assert isinstance(h["metadata"], dict)
        assert isinstance(h["score"], float)

    texts = {h["text"] for h in hits}
    assert "chunk-0" in texts, f"{name} did not return the matching chunk in top-3"
