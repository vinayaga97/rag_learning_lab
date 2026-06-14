"""Data shapes shared by every layer of the RAG pipeline.

This module is intentionally data-only. The behavioural interfaces live
next to the layer they govern:
    * `rag_lab.chunkers.base.Chunker`  — chunker callable contract
    * `rag_lab.stores.base.VectorStore` — vector store contract
"""

from __future__ import annotations

from typing import Any, TypedDict


class PageMeta(TypedDict):
    source: str
    page: int


class Page(TypedDict):
    page_content: str
    metadata: PageMeta


class ChunkMeta(TypedDict, total=False):
    source: str
    chunker: str
    section: str
    page: int
    oversized: bool


class Chunk(TypedDict):
    text: str
    metadata: ChunkMeta


class Hit(TypedDict):
    text: str
    metadata: dict[str, Any]
    score: float


class GoldenItem(TypedDict):
    question: str
    evidence: str
    paper: str
