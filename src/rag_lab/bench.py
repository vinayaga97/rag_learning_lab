"""Unified benchmark CLI — replaces the three legacy compare/eval scripts.

    python -m rag_lab.bench chunkers
    python -m rag_lab.bench stores --query "What is multi-head attention?"
    python -m rag_lab.bench matrix
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_lab.eval.golden import load_golden
from rag_lab.experiment import (
    chunk_pages,
    chunk_stats,
    query_stores,
    run_matrix,
)
from rag_lab.ingest.pdf_loader import load_all_pdfs
from rag_lab.registry import CHUNKERS

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPERS_DIR = str(REPO_ROOT / "papers")


def cmd_chunkers(args: argparse.Namespace) -> None:
    pages = load_all_pdfs(args.papers_dir)
    print(f"Loaded {len(pages)} pages from {args.papers_dir}\n")
    print(f"{'Chunker':<14} {'Chunks':>7} {'Avg':>7} {'Min':>6} {'Max':>6} {'Oversz':>7} {'Time':>9}")
    print("-" * 60)
    for name in CHUNKERS:
        chunks, elapsed = chunk_pages(name, pages, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        s = chunk_stats(name, chunks, elapsed)
        print(
            f"{name:<14} {s.count:>7} {s.avg_size:>7.0f} {s.min_size:>6} "
            f"{s.max_size:>6} {s.oversized:>7} {s.elapsed_s:>8.3f}s"
        )


def cmd_stores(args: argparse.Namespace) -> None:
    pages = load_all_pdfs(args.papers_dir)
    print(f"Query: {args.query!r} | chunker={args.chunker}\n")
    results = query_stores(pages, args.query, chunker_name=args.chunker, k=args.k)

    print(f"{'Store':<8} {'Index(ms)':>11} {'Query(ms)':>11}")
    print("-" * 34)
    for sname, (_, index_ms, query_ms) in results.items():
        print(f"{sname:<8} {index_ms:>10.2f} {query_ms:>10.2f}")

    print(f"\n--- Top-{args.k} results per store ---")
    for sname, (hits, _, _) in results.items():
        print(f"\n[{sname}]")
        for i, h in enumerate(hits):
            preview = h["text"][:120].replace("\n", " ")
            print(f"  {i+1}. (score={h['score']:.4f}) {preview}...")


def cmd_matrix(args: argparse.Namespace) -> None:
    pages = load_all_pdfs(args.papers_dir)
    golden = load_golden()
    print(f"Pages: {len(pages)} | Golden questions: {len(golden)}\n")

    header = f"{'Chunker':<14} {'Store':<8} {'Chunks':>7} {'Recall@5':>10} {'MRR':>8} {'Idx(ms)':>9} {'Qry(ms)':>9}"
    print(header)
    print("-" * len(header))

    chunk_kwargs = {"chunk_size": args.chunk_size, "chunk_overlap": args.chunk_overlap}
    results = run_matrix(pages, golden, k=args.k, chunk_kwargs=chunk_kwargs)

    best = max(results, key=lambda r: r.recall_at_5, default=None)
    for r in results:
        print(
            f"{r.chunker:<14} {r.store:<8} {r.n_chunks:>7} "
            f"{r.recall_at_5:>10.2%} {r.mrr:>8.3f} "
            f"{r.index_ms:>8.1f}  {r.query_ms:>8.2f}"
        )
    if best:
        print(f"\nBest combo: {best.chunker} + {best.store} (Recall@5 = {best.recall_at_5:.0%})")


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-lab-bench", description="RAG Lab benchmark CLI")
    parser.add_argument("--papers-dir", default=PAPERS_DIR)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=80)

    sub = parser.add_subparsers(dest="cmd", required=True)

    sub_c = sub.add_parser("chunkers", help="Compare chunker counts/size/time")
    sub_c.set_defaults(func=cmd_chunkers)

    sub_s = sub.add_parser("stores", help="Compare vector stores against one query")
    sub_s.add_argument("--query", default="What is multi-head attention?")
    sub_s.add_argument("--chunker", default="recursive", choices=list(CHUNKERS.keys()))
    sub_s.add_argument("-k", type=int, default=5)
    sub_s.set_defaults(func=cmd_stores)

    sub_m = sub.add_parser("matrix", help="Full chunker × store evaluation against golden set")
    sub_m.add_argument("-k", type=int, default=5)
    sub_m.set_defaults(func=cmd_matrix)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
