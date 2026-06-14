"""End-to-end RAG pipeline: ingest → chunk → embed → store → llm.

CLI:
    python -m rag_lab.pipeline "What is multi-head attention?"
    python -m rag_lab.pipeline "What optimizer is used?" --chunker section --store faiss
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from rag_lab.embed.sentence_transformer import embed_query, embed_texts
from rag_lab.ingest.pdf_loader import load_all_pdfs
from rag_lab.llm.openai_client import USER_TEMPLATE, generate
from rag_lab.registry import CHUNKERS, DEFAULT_CHUNK_KWARGS, STORE_NAMES, build_store
from rag_lab.stores.base import VectorStore
from rag_lab.types import Chunk, Hit

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPERS_DIR = str(REPO_ROOT / "papers")


def build_pipeline(
    chunker_name: str = "section",
    store_name: str = "qdrant",
    *,
    papers_dir: str = PAPERS_DIR,
    chunk_kwargs: dict | None = None,
) -> tuple[VectorStore, list[Chunk]]:
    pages = load_all_pdfs(papers_dir)
    chunk_fn = CHUNKERS[chunker_name]
    chunks = chunk_fn(pages, **{**DEFAULT_CHUNK_KWARGS, **(chunk_kwargs or {})})
    embeddings = embed_texts([c["text"] for c in chunks])
    store = build_store(store_name, dim=embeddings.shape[1], collection="rag")
    store.add(chunks, embeddings)
    return store, chunks


def retrieve(store: VectorStore, question: str, k: int = 5) -> list[Hit]:
    return store.search(embed_query(question), k=k)


def ask(store: VectorStore, question: str, k: int = 5) -> str | None:
    hits = retrieve(store, question, k=k)
    context = "\n\n---\n\n".join(h["text"] for h in hits)

    print(f"Question: {question}\n")
    print(f"Retrieved {len(hits)} chunks:")
    for i, h in enumerate(hits):
        preview = h["text"][:100].replace("\n", " ")
        print(f"  {i+1}. (score={h['score']:.4f}) {preview}...")

    user_msg = USER_TEMPLATE.format(context=context, question=question)
    print(f"\n--- Prompt sent to LLM ({len(user_msg)} chars) ---")
    print(user_msg[:500])
    if len(user_msg) > 500:
        print(f"  ... ({len(user_msg) - 500} more chars)")

    answer = generate(question, context)
    if answer is None:
        print("\n[Set OPENAI_API_KEY in .env to enable generation.]")
        return None
    print(f"\nAnswer: {answer}")
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Pipeline")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--chunker", default="section", choices=list(CHUNKERS.keys()))
    parser.add_argument("--store", default="qdrant", choices=list(STORE_NAMES))
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    print(f"Building pipeline: chunker={args.chunker}, store={args.store}\n")
    store, chunks = build_pipeline(args.chunker, args.store)
    print(f"Indexed {len(chunks)} chunks\n")
    ask(store, args.question, k=args.k)


if __name__ == "__main__":
    main()
