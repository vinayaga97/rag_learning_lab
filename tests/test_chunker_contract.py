"""Every chunker returns list[Chunk] with required keys + chunker tag."""

from __future__ import annotations

import pytest

from rag_lab.chunkers.base import Chunker
from rag_lab.registry import CHUNKERS
from rag_lab.types import Page

SAMPLE_PAGES: list[Page] = [
    {
        "page_content": (
            "Transformers use self-attention.\n\n"
            "Multi-head attention runs several attention layers in parallel. "
            "Each head learns to attend to different positions and representation subspaces.\n\n"
            "Positional encodings use sinusoidal functions of different frequencies. "
            "This lets the model learn relative positions without recurrence.\n\n"
            "The Adam optimizer is used with a custom learning rate schedule. "
            "Dropout regularization is applied to the sub-layer outputs."
        ) * 4,
        "metadata": {"source": "/tmp/fake.pdf", "page": 0},
    },
]


@pytest.mark.parametrize("name", list(CHUNKERS))
def test_chunker_returns_typed_chunks(name: str) -> None:
    fn = CHUNKERS[name]
    assert isinstance(fn, Chunker), f"{name} does not satisfy the Chunker Protocol"
    chunks = fn(SAMPLE_PAGES, chunk_size=200, chunk_overlap=20)
    assert isinstance(chunks, list)
    assert chunks, f"{name} produced no chunks"
    for c in chunks:
        assert isinstance(c, dict)
        assert isinstance(c["text"], str) and c["text"]
        assert isinstance(c["metadata"], dict)
        assert isinstance(c["metadata"].get("chunker"), str)
