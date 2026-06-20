"""Persistent vector database — embed once, store on disk, browse later.

Everywhere else in the lab, embeddings are computed on the fly and indexed
into ephemeral stores (FAISS in-memory, Qdrant `:memory:`, Chroma
EphemeralClient) that vanish when the process exits. This module is the
opposite: it builds a *concrete* on-disk Chroma database under `vector_db/`
that you can populate once and then browse — which collections exist, how
many vectors, and the actual chunk text / metadata / embedding for each row.

One collection per chunker (`chunks_semantic`, `chunks_recursive`, ...), each
holding the chunks from all papers. Filter by paper via the `source` metadata.

CLI:
    python -m rag_lab.vectordb            # build (skip collections already present)
    python -m rag_lab.vectordb --rebuild  # recompute everything from scratch
"""

from __future__ import annotations

import argparse
from pathlib import Path

import chromadb
import numpy as np

from rag_lab.embed.sentence_transformer import embed_texts
from rag_lab.experiment import chunk_pages
from rag_lab.ingest.pdf_loader import load_all_pdfs
from rag_lab.registry import CHUNKERS, DEFAULT_CHUNK_KWARGS

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_DIR = str(REPO_ROOT / "vector_db")
PAPERS_DIR = str(REPO_ROOT / "papers")

COLLECTION_PREFIX = "chunks_"


def get_client() -> chromadb.ClientAPI:
    """A persistent Chroma client rooted at `vector_db/` (created on first use)."""
    return chromadb.PersistentClient(path=DB_DIR)


def collection_name(chunker: str) -> str:
    return f"{COLLECTION_PREFIX}{chunker}"


def build_persistent_db(
    chunkers: list[str] | None = None,
    *,
    rebuild: bool = False,
    chunk_kwargs: dict | None = None,
    papers_dir: str = PAPERS_DIR,
) -> dict[str, int]:
    """Persist one Chroma collection per chunker. Returns {collection: count}.

    `rebuild=False` (default) is the static path: a collection that already
    exists is left untouched. `rebuild=True` drops and recomputes it — the
    "on the fly" path.
    """
    chunkers = chunkers or list(CHUNKERS.keys())
    kwargs = {**DEFAULT_CHUNK_KWARGS, **(chunk_kwargs or {})}
    client = get_client()
    pages = load_all_pdfs(papers_dir)

    existing = {c.name for c in client.list_collections()}
    summary: dict[str, int] = {}

    for cname in chunkers:
        coll = collection_name(cname)
        if coll in existing and not rebuild:
            summary[coll] = client.get_collection(coll).count()
            continue
        if coll in existing:
            client.delete_collection(coll)

        chunks, _ = chunk_pages(cname, pages, **kwargs)
        if not chunks:
            continue
        embeddings = embed_texts([c["text"] for c in chunks])

        collection = client.create_collection(
            name=coll, metadata={"hnsw:space": "cosine", "chunker": cname}
        )
        collection.add(
            ids=[f"{cname}-{i}" for i in range(len(chunks))],
            embeddings=[e.tolist() for e in embeddings],
            documents=[c["text"] for c in chunks],
            metadatas=[
                {
                    k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                    for k, v in c.get("metadata", {}).items()
                }
                or {"chunker": cname}
                for c in chunks
            ],
        )
        summary[coll] = collection.count()

    return summary


def list_collections() -> list[dict]:
    """Each persisted collection with its name, vector count, and dimension."""
    client = get_client()
    out: list[dict] = []
    for c in client.list_collections():
        coll = client.get_collection(c.name)
        peek = coll.peek(limit=1)
        embs = peek.get("embeddings")
        dim = len(embs[0]) if embs is not None and len(embs) else 0
        out.append({"name": c.name, "count": coll.count(), "dim": dim})
    return out


def get_records(name: str, limit: int = 50, offset: int = 0) -> list[dict]:
    """Rows of a collection: id, text, metadata, and the embedding vector."""
    client = get_client()
    coll = client.get_collection(name)
    data = coll.get(
        limit=limit, offset=offset, include=["documents", "metadatas", "embeddings"]
    )
    ids = data.get("ids") or []
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []
    embs = data.get("embeddings")
    if embs is None:
        embs = []

    rows: list[dict] = []
    for i in range(len(ids)):
        vec = np.array(embs[i]) if i < len(embs) else np.array([])
        rows.append(
            {
                "id": ids[i],
                "text": docs[i] if i < len(docs) else "",
                "metadata": metas[i] if i < len(metas) else {},
                "embedding": vec,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the persistent vector DB")
    parser.add_argument("--rebuild", action="store_true", help="recompute existing collections")
    args = parser.parse_args()

    print(f"Building persistent vector DB at {DB_DIR} (rebuild={args.rebuild})\n")
    summary = build_persistent_db(rebuild=args.rebuild)
    for coll, count in summary.items():
        print(f"  {coll}: {count} vectors")
    print(f"\nDone. {len(summary)} collections.")


if __name__ == "__main__":
    main()
