"""RAG Chunking Lab — five-layer pipeline (ingest → chunk → embed → store → llm).

Public interfaces re-exported here for discoverability:

    from rag_lab import Chunker, VectorStore
    from rag_lab import Page, Chunk, Hit, GoldenItem
"""

from rag_lab.chunkers.base import Chunker
from rag_lab.stores.base import VectorStore
from rag_lab.types import Chunk, GoldenItem, Hit, Page

__version__ = "0.1.0"

__all__ = [
    "Chunker",
    "VectorStore",
    "Page",
    "Chunk",
    "Hit",
    "GoldenItem",
    "__version__",
]
