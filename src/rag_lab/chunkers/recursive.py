"""Recursive Character Text Splitter.

Tries separators in order: paragraph → newline → space → character.
Backs off to smaller separators only when chunks exceed the size limit.
"""

from __future__ import annotations

from rag_lab.types import Chunk, Page

SEPARATORS = ["\n\n", "\n", " ", ""]


def _split_on(text: str, separator: str) -> list[str]:
    if not separator:
        return list(text)
    return text.split(separator)


def _recursive_split(text: str, separators: list[str], chunk_size: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    sep = separators[0] if separators else ""
    remaining_seps = separators[1:] if separators else []
    pieces = _split_on(text, sep)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = piece if not current else current + sep + piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(piece) > chunk_size and remaining_seps:
                chunks.extend(_recursive_split(piece, remaining_seps, chunk_size))
            else:
                chunks.append(piece)
            current = ""
    if current:
        chunks.append(current)
    return chunks


def _add_overlap(chunks: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(chunks) <= 1:
        return chunks
    result = [chunks[0]]
    for i in range(1, len(chunks)):
        prefix = chunks[i - 1][-overlap:]
        result.append(prefix + chunks[i])
    return result


def chunk(pages: list[Page], chunk_size: int = 800, chunk_overlap: int = 80) -> list[Chunk]:
    """Implements `rag_lab.chunkers.base.Chunker`."""
    results: list[Chunk] = []
    for page in pages:
        text = page["page_content"]
        raw_chunks = _recursive_split(text, SEPARATORS, chunk_size)
        raw_chunks = _add_overlap(raw_chunks, chunk_overlap)
        for c in raw_chunks:
            c = c.strip()
            if len(c) < 20:
                continue
            results.append({
                "text": c,
                "metadata": {**page["metadata"], "chunker": "recursive"},
            })
    return results
