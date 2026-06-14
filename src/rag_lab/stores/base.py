"""VectorStore interface — the contract every store in this package satisfies.

Defined as a runtime-checkable Protocol so concrete stores don't have to
inherit from anything: structural conformance is enough. `isinstance(s,
VectorStore)` works at runtime, which is what `tests/test_store_contract.py`
relies on.

A new store only needs three things:
    * `add(chunks, embeddings) -> None`
    * `search(query_embedding, k=5) -> list[Hit]`
    * a `count` property returning the number of indexed vectors
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from rag_lab.types import Chunk, Hit


@runtime_checkable
class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None: ...
    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[Hit]: ...

    @property
    def count(self) -> int: ...


__all__ = ["VectorStore"]
