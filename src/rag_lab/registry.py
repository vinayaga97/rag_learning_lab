"""Single source of truth for chunker and store choices.

Every caller — Gradio app, bench CLI, pipeline, eval — looks up the same
keys here. Add a new chunker/store in one place and it shows up everywhere.
"""

from __future__ import annotations

from rag_lab.chunkers import character, recursive, section_wise, semantic
from rag_lab.chunkers.base import Chunker
from rag_lab.stores.base import VectorStore
from rag_lab.stores.chroma_store import ChromaStore
from rag_lab.stores.faiss_store import FaissStore
from rag_lab.stores.qdrant_store import QdrantStore

DEFAULT_CHUNK_KWARGS: dict[str, int] = {"chunk_size": 800, "chunk_overlap": 80}

CHUNKERS: dict[str, Chunker] = {
    "recursive": recursive.chunk,
    "character": character.chunk,
    "section": section_wise.chunk,
    "semantic": semantic.chunk,
}

# Display names used by the Gradio UI, mapped to canonical keys.
CHUNKER_DISPLAY: dict[str, str] = {
    "Recursive": "recursive",
    "Character": "character",
    "Section-wise": "section",
    "Semantic": "semantic",
}

STORE_NAMES: tuple[str, ...] = ("faiss", "qdrant", "chroma")

STORE_DISPLAY: dict[str, str] = {
    "FAISS": "faiss",
    "Qdrant": "qdrant",
    "Chroma": "chroma",
}


def build_store(name: str, dim: int, collection: str = "lab") -> VectorStore:
    key = name.lower()
    if key == "faiss":
        return FaissStore(dimension=dim)
    if key == "qdrant":
        return QdrantStore(dimension=dim, collection_name=collection)
    if key == "chroma":
        return ChromaStore(collection_name=collection)
    raise ValueError(f"unknown store {name!r}; choose from {STORE_NAMES}")
