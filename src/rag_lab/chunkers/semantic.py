"""Semantic Chunker.

Splits text into sentences, embeds rolling groups of sentences, and places
chunk boundaries where embedding similarity between consecutive groups drops
below a threshold (mean − 1·std of all similarities). Slower than the others
because it embeds during chunking.
"""

from __future__ import annotations

import re

import numpy as np

from rag_lab.embed.sentence_transformer import cosine_similarity, embed_texts
from rag_lab.types import Chunk, Page


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in parts if len(s.strip()) > 10]


def _group_sentences(sentences: list[str], window: int = 3) -> list[str]:
    groups: list[str] = []
    for i in range(len(sentences)):
        start = max(0, i - window // 2)
        end = min(len(sentences), i + window // 2 + 1)
        groups.append(" ".join(sentences[start:end]))
    return groups


def chunk(
    pages: list[Page],
    chunk_size: int = 800,
    chunk_overlap: int = 80,
    similarity_threshold: float | None = None,
) -> list[Chunk]:
    """Implements `rag_lab.chunkers.base.Chunker`."""
    full_text = "\n".join(p["page_content"] for p in pages)
    base_meta = {k: v for k, v in pages[0]["metadata"].items()} if pages else {}

    sentences = _split_sentences(full_text)
    if len(sentences) < 3:
        return [{"text": full_text, "metadata": {**base_meta, "chunker": "semantic"}}]

    groups = _group_sentences(sentences, window=3)
    embeddings = embed_texts(groups)

    similarities = [
        cosine_similarity(embeddings[i], embeddings[i + 1])
        for i in range(len(embeddings) - 1)
    ]

    if similarity_threshold is None:
        similarity_threshold = float(np.mean(similarities) - np.std(similarities))

    breakpoints = [i + 1 for i, sim in enumerate(similarities) if sim < similarity_threshold]
    breakpoints = [0] + breakpoints + [len(sentences)]

    results: list[Chunk] = []
    for i in range(len(breakpoints) - 1):
        start, end = breakpoints[i], breakpoints[i + 1]
        chunk_text = " ".join(sentences[start:end]).strip()
        if len(chunk_text) < 20:
            continue

        meta = {**base_meta, "chunker": "semantic"}

        if len(chunk_text) > chunk_size * 2:
            pieces: list[str] = []
            words = chunk_text.split()
            current = ""
            for w in words:
                candidate = current + " " + w if current else w
                if len(candidate) > chunk_size:
                    if current:
                        pieces.append(current)
                    current = w
                else:
                    current = candidate
            if current:
                pieces.append(current)
            for p in pieces:
                results.append({"text": p.strip(), "metadata": meta})
        else:
            results.append({"text": chunk_text, "metadata": meta})
    return results
