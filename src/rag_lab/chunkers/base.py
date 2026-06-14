"""Chunker interface — the contract every chunker in this package satisfies.

A chunker is a callable: `chunk(pages, chunk_size=800, chunk_overlap=80) -> list[Chunk]`.
We express that as a runtime-checkable Protocol with `__call__` so:
    * `isinstance(fn, Chunker)` works
    * IDEs see the argument names and return type at call sites
    * adding a new chunker is "write a function with this signature" — no
      base class, no registration boilerplate beyond `rag_lab.registry`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rag_lab.types import Chunk, Page


@runtime_checkable
class Chunker(Protocol):
    def __call__(
        self,
        pages: list[Page],
        chunk_size: int = 800,
        chunk_overlap: int = 80,
    ) -> list[Chunk]: ...


__all__ = ["Chunker"]
