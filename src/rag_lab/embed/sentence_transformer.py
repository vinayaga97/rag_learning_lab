"""Embed layer: text → vectors.

The default embedder is `nomic-embed-text-v1.5` — chosen by the Experiment 3
benchmark (best recall/precision; see EXPERIMENTS.md). It is retrieval-tuned and
asymmetric, so passages and queries get different prefixes:
    embed_texts(...)  → passages  (search_document:)
    embed_query(...)  → queries   (search_query:)
Routing through `rag_lab.embed.models.Embedder` keeps those prefixes correct.

`get_model()` still returns the mpnet sentence-transformer — it is used only for
its tokenizer (the 384-token truncation diagnostic), not for embedding.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDER_KEY = "nomic"

_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
_model: SentenceTransformer | None = None
_default_embedder = None


def _default():
    global _default_embedder
    if _default_embedder is None:
        from rag_lab.embed.models import get_embedder

        _default_embedder = get_embedder(DEFAULT_EMBEDDER_KEY)
    return _default_embedder


def get_model() -> SentenceTransformer:
    """The mpnet model — kept for its tokenizer (truncation diagnostics)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def embed_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Embed passages/documents with the default embedder."""
    return _default().embed_passages(list(texts))


def embed_queries(texts: list[str]) -> np.ndarray:
    """Embed queries with the default embedder (asymmetric prefix)."""
    return _default().embed_queries(list(texts))


def embed_query(text: str) -> np.ndarray:
    return embed_queries([text])[0]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))
