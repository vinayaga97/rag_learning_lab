"""Embedding-model registry — swap the embedder for benchmarking (Experiment 3).

The default pipeline uses all-mpnet-base-v2 (see `sentence_transformer.py`). This
module lets us hold parser/chunker fixed and vary ONLY the embedding model, to
find which one lifts the retrieval ceiling.

Two backends:
- "st"     — local sentence-transformers models (downloaded + cached on first use).
- "openai" — hosted text-embedding-3-* (needs OPENAI_API_KEY).

Retrieval-tuned models want asymmetric prefixes (a query instruction and/or a
passage tag); each config carries its own. All vectors are L2-normalized so the
inner product used by the stores equals cosine similarity.

NOTE: cosine scores are NOT comparable across models (different vector-space
calibration). Compare models on recall / MRR / oracle, not raw score magnitude.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass
class EmbedderConfig:
    key: str
    backend: str  # "st" | "openai"
    model_id: str
    dim: int
    max_tokens: int
    query_prefix: str = ""
    passage_prefix: str = ""
    trust_remote_code: bool = False


REGISTRY: dict[str, EmbedderConfig] = {
    "mpnet": EmbedderConfig(
        "mpnet", "st", "sentence-transformers/all-mpnet-base-v2", 768, 384,
    ),
    "bge-base": EmbedderConfig(
        "bge-base", "st", "BAAI/bge-base-en-v1.5", 768, 512,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    "bge-large": EmbedderConfig(
        "bge-large", "st", "BAAI/bge-large-en-v1.5", 1024, 512,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    "nomic": EmbedderConfig(
        "nomic", "st", "nomic-ai/nomic-embed-text-v1.5", 768, 8192,
        query_prefix="search_query: ", passage_prefix="search_document: ",
        trust_remote_code=True,
    ),
    "openai-small": EmbedderConfig(
        "openai-small", "openai", "text-embedding-3-small", 1536, 8191,
    ),
    "openai-large": EmbedderConfig(
        "openai-large", "openai", "text-embedding-3-large", 3072, 8191,
    ),
}

DEFAULT_MODELS = ("mpnet", "bge-base", "bge-large", "nomic", "openai-small")


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / (norms + 1e-10)


class Embedder:
    """Lazily loads its backend; embeds passages/queries with the right prefix."""

    def __init__(self, cfg: EmbedderConfig):
        self.cfg = cfg
        self._model = None

    def _st_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.cfg.model_id, trust_remote_code=self.cfg.trust_remote_code
            )
            # Cap the sequence length. nomic defaults to 8192 and pads statically,
            # so the attention buffer (batch × heads × seq²) explodes past the
            # MPS/Metal buffer cap ("Invalid buffer size: 12.69 GiB"). Our chunks
            # are ≤~300 tokens, so capping at 1024 is lossless here.
            try:
                current = self._model.max_seq_length or 1024
                self._model.max_seq_length = min(current, 1024)
            except Exception:
                pass
        return self._model

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, self.cfg.passage_prefix)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, self.cfg.query_prefix)

    def _embed(self, texts: list[str], prefix: str) -> np.ndarray:
        prefixed = [prefix + t for t in texts] if prefix else list(texts)
        if self.cfg.backend == "st":
            # Small batch keeps the attention buffer bounded on MPS for large
            # custom models (e.g. nomic) while staying fast enough on CPU.
            return self._st_model().encode(
                prefixed, batch_size=16, normalize_embeddings=True
            )
        if self.cfg.backend == "openai":
            return self._openai_embed(prefixed)
        raise ValueError(f"unknown backend {self.cfg.backend!r}")

    def _openai_embed(self, texts: list[str], batch: int = 256) -> np.ndarray:
        import openai

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set — needed for openai embedders")
        client = openai.OpenAI(api_key=api_key)
        vecs: list[list[float]] = []
        for i in range(0, len(texts), batch):
            resp = client.embeddings.create(model=self.cfg.model_id, input=texts[i : i + batch])
            vecs.extend(d.embedding for d in resp.data)
        return _normalize(np.array(vecs, dtype="float32"))


def get_embedder(key: str) -> Embedder:
    try:
        return Embedder(REGISTRY[key])
    except KeyError:
        raise ValueError(f"unknown embedder {key!r}; choose from {list(REGISTRY)}")
