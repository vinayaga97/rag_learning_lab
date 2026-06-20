"""Unified benchmark CLI — replaces the three legacy compare/eval scripts.

    python -m rag_lab.bench chunkers
    python -m rag_lab.bench stores --query "What is multi-head attention?"
    python -m rag_lab.bench matrix
    python -m rag_lab.bench parser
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


def cmd_parser(args: argparse.Namespace) -> None:
    """Experiment 1: vary only the PDF parser (recursive@800, mpnet held fixed)."""
    from rag_lab.eval.diagnostics import run_parser_experiment

    golden = load_golden()
    print(
        f"Experiment 1 — Parser sweep   "
        f"baseline: {args.chunker}@{args.chunk_size}, all-mpnet-base-v2, k={args.k}, "
        f"{len(golden)} golden Qs\n"
    )
    results = run_parser_experiment(
        args.papers_dir, golden,
        chunker=args.chunker, chunk_size=args.chunk_size, k=args.k,
        progress=lambda m: print(f"  …{m}"),
    )

    header = (
        f"{'Parser':<12} {'Chars':>8} {'Chunks':>7} {'Recall@5':>9} {'MRR':>7} "
        f"{'Top-1':>7} {'Top-5':>7} {'Oracle':>7} {'EvFnd%':>7} {'Dead%':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for res in results:
        r = res["row"].retrieval
        print(
            f"{res['parser']:<12} {res['chars']:>8} {res['row'].intrinsic.count:>7} "
            f"{r.recall_at_k:>9.2f} {r.mrr:>7.3f} {r.mean_top1_score:>7.3f} "
            f"{r.mean_topk_score:>7.3f} {r.oracle_ceiling:>7.3f} "
            f"{r.evidence_found_pct:>7.0f} {r.dead_chunk_pct:>7.1f}"
        )

    best_oracle = max(results, key=lambda x: x["row"].retrieval.oracle_ceiling)
    best_recall = max(results, key=lambda x: x["row"].retrieval.recall_at_k)
    print(
        f"\nBest by oracle ceiling: {best_oracle['parser']}"
        f"   |   Best by recall: {best_recall['parser']}"
    )


def cmd_embed(args: argparse.Namespace) -> None:
    """Experiment 3: vary only the embedding model (pypdf, recursive@800 held fixed)."""
    from dotenv import load_dotenv

    load_dotenv()  # openai embedders need OPENAI_API_KEY
    from rag_lab.eval.diagnostics import run_embedding_experiment

    golden = load_golden()
    model_keys = args.models.split(",") if args.models else None
    print(
        f"Experiment 3 — Embedding-model sweep   "
        f"baseline: pypdf, {args.chunker}@{args.chunk_size}, k={args.k}, {len(golden)} golden Qs"
    )
    print("(cosine scores are NOT comparable across models — judge on recall / MRR / oracle)\n")
    results = run_embedding_experiment(
        args.papers_dir, golden,
        model_keys=model_keys, chunker=args.chunker, chunk_size=args.chunk_size, k=args.k,
        progress=lambda m: print(f"  …{m}"),
    )

    header = (
        f"{'Model':<14} {'Dim':>5} {'Recall@5':>9} {'MRR':>7} "
        f"{'Top-1':>7} {'Top-5':>7} {'Oracle':>7} {'EvFnd%':>7} {'Dead%':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for res in results:
        r = res["row"].retrieval
        print(
            f"{res['model']:<14} {res['dim']:>5} {r.recall_at_k:>9.2f} {r.mrr:>7.3f} "
            f"{r.mean_top1_score:>7.3f} {r.mean_topk_score:>7.3f} {r.oracle_ceiling:>7.3f} "
            f"{r.evidence_found_pct:>7.0f} {r.dead_chunk_pct:>7.1f}"
        )

    best_oracle = max(results, key=lambda x: x["row"].retrieval.oracle_ceiling)
    best_recall = max(results, key=lambda x: x["row"].retrieval.recall_at_k)
    print(
        f"\nBest by oracle ceiling: {best_oracle['model']}"
        f"   |   Best by recall: {best_recall['model']}"
    )


def cmd_chunker(args: argparse.Namespace) -> None:
    """Experiment 2: chunker × chunk_size sweep under a chosen embedding model."""
    from dotenv import load_dotenv

    load_dotenv()
    from rag_lab.embed.models import get_embedder
    from rag_lab.eval.diagnostics import run_sweep

    golden = load_golden()
    pages = load_all_pdfs(args.papers_dir)
    sizes = [int(s) for s in args.sizes.split(",") if s.strip().isdigit()]
    chunkers = [c for c in CHUNKERS if not (args.no_semantic and c == "semantic")]
    embedder = get_embedder(args.embedder)

    print(
        f"Experiment 2 — Chunker sweep   embedder={args.embedder}, sizes={sizes}, "
        f"k={args.k}, {len(golden)} golden Qs   chunkers={chunkers}\n"
    )
    rows = run_sweep(
        pages, golden, chunk_sizes=sizes, chunkers=chunkers, k=args.k,
        embedder=embedder, compute_oracle=True,
        progress=lambda m: print(f"  …{m}"),
    )

    header = (
        f"{'Cell':<18} {'Chunks':>7} {'Recall@5':>9} {'MRR':>7} "
        f"{'Top-1':>7} {'Top-5':>7} {'Oracle':>7} {'Dead%':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        rt = r.retrieval
        print(
            f"{r.chunker + '@' + str(r.chunk_size):<18} {r.intrinsic.count:>7} "
            f"{rt.recall_at_k:>9.2f} {rt.mrr:>7.3f} {rt.mean_top1_score:>7.3f} "
            f"{rt.mean_topk_score:>7.3f} {rt.oracle_ceiling:>7.3f} {rt.dead_chunk_pct:>7.1f}"
        )
    best = max(rows, key=lambda r: (r.retrieval.recall_at_k, r.retrieval.mrr))
    print(f"\nBest (recall, then MRR): {best.chunker}@{best.chunk_size} "
          f"(recall={best.retrieval.recall_at_k:.2f}, MRR={best.retrieval.mrr:.3f})")


def cmd_judge(args: argparse.Namespace) -> None:
    """Experiment 4: LLM-judged context precision@k for a curated set of configs.

    Precision = fraction of retrieved chunks gpt-4o judges relevant — the direct,
    substring-free measure of 'irrelevant context'. Compares the original baseline,
    the benchmarked winner, and the high-recall character 'trap'.
    """
    import os

    from dotenv import load_dotenv

    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set — the LLM-judge needs it. Add it to .env.")
        return

    from rag_lab.embed.models import get_embedder
    from rag_lab.eval.diagnostics import run_cell
    from rag_lab.eval.judge import JUDGE_MAX_QUERIES

    golden = load_golden()
    pages = load_all_pdfs(args.papers_dir)
    configs = [
        ("mpnet", "recursive", 800),   # original baseline
        ("nomic", "recursive", 800),   # embedder upgrade only
        ("nomic", "section", 1200),    # benchmarked winner
        ("nomic", "character", 800),   # high-recall, low-precision trap
    ]
    n_judged = min(JUDGE_MAX_QUERIES, len(golden))
    print(
        f"Experiment 4 — LLM-judge context precision   k={args.k}, "
        f"judging first {n_judged} of {len(golden)} golden Qs (gpt-4o)\n"
    )

    embedders: dict = {}
    qcache: dict = {}
    header = f"{'Config':<26} {'Recall@5':>9} {'MRR':>7} {'Oracle':>7} {'Precision@k':>12}"
    print(header)
    print("-" * len(header))
    for ek, ch, sz in configs:
        if ek not in embedders:
            embedders[ek] = get_embedder(ek)
            qcache[ek] = embedders[ek].embed_queries([g["question"] for g in golden])
        print(f"  …judging {ek}+{ch}@{sz}…", flush=True)
        row = run_cell(
            ch, pages, golden, chunk_size=sz, k=args.k, query_embeddings=qcache[ek],
            compute_oracle=True, use_judge=True, embedder=embedders[ek],
        )
        rt = row.retrieval
        pj = row.judge.context_precision_at_k if row.judge else None
        prec = "n/a" if pj is None else f"{pj:.3f}"
        print(
            f"{ek + '+' + ch + '@' + str(sz):<26} {rt.recall_at_k:>9.2f} "
            f"{rt.mrr:>7.3f} {rt.oracle_ceiling:>7.3f} {prec:>12}"
        )


def cmd_rerank(args: argparse.Namespace) -> None:
    """Experiment 5: cross-encoder reranking vs plain retrieval (nomic + section@1200)."""
    from dotenv import load_dotenv

    load_dotenv()
    from rag_lab.eval.diagnostics import run_rerank_experiment

    golden = load_golden()
    print(
        f"Experiment 5 — Reranking   embedder=nomic, chunker=section@1200, "
        f"retrieve_k={args.retrieve_k}, {len(golden)} golden Qs (precision: first 20, gpt-4o)\n"
    )
    results = run_rerank_experiment(
        args.papers_dir, golden, retrieve_k=args.retrieve_k, use_judge=not args.no_judge,
        progress=lambda m: print(f"  …{m}…", flush=True),
    )

    header = f"{'Variant':<16} {'Recall':>7} {'MRR':>7} {'Precision@k':>12}"
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        prec = "n/a" if r["precision"] is None else f"{r['precision']:.3f}"
        print(f"{r['variant']:<16} {r['recall']:>7.2f} {r['mrr']:>7.3f} {prec:>12}")


def cmd_hybrid(args: argparse.Namespace) -> None:
    """Experiment 6: BM25 + dense hybrid (RRF) vs dense-only (nomic + section@1200)."""
    from dotenv import load_dotenv

    load_dotenv()
    from rag_lab.eval.diagnostics import run_hybrid_experiment

    golden = load_golden()
    print(
        f"Experiment 6 — Hybrid (BM25 + dense, RRF)   embedder=nomic, section@1200, "
        f"retrieve_k={args.retrieve_k}, final_k={args.final_k}, {len(golden)} golden Qs "
        f"(precision: first 20, gpt-4o)\n"
    )
    results = run_hybrid_experiment(
        args.papers_dir, golden,
        retrieve_k=args.retrieve_k, final_k=args.final_k,
        use_judge=not args.no_judge,
        progress=lambda m: print(f"  …{m}…", flush=True),
    )

    header = f"{'Variant':<16} {'Recall':>7} {'MRR':>7} {'Precision@k':>12}"
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        prec = "n/a" if r["precision"] is None else f"{r['precision']:.3f}"
        print(f"{r['variant']:<16} {r['recall']:>7.2f} {r['mrr']:>7.3f} {prec:>12}")
    best = max(results, key=lambda r: (r["recall"], r["mrr"]))
    print(f"\nBest (recall, then MRR): {best['variant']} "
          f"(recall={best['recall']:.2f}, MRR={best['mrr']:.3f})")


def cmd_reranker(args: argparse.Namespace) -> None:
    """Experiment 7: same hybrid retrieval, vary only the reranker (none / local / Cohere)."""
    from dotenv import load_dotenv

    load_dotenv()
    from rag_lab.eval.diagnostics import run_reranker_experiment

    golden = load_golden()
    kinds = [k.strip() for k in args.rerankers.split(",") if k.strip()]
    print(
        f"Experiment 7 — Reranker comparison   hybrid(RRF) fixed, nomic + section@1200, "
        f"retrieve_k={args.retrieve_k}, final_k={args.final_k}, {len(golden)} golden Qs "
        f"(precision: first 20, gpt-4o)\n"
    )
    results = run_reranker_experiment(
        args.papers_dir, golden,
        retrieve_k=args.retrieve_k, final_k=args.final_k, rerankers=kinds,
        use_judge=not args.no_judge,
        progress=lambda m: print(f"  …reranker={m}…", flush=True),
    )

    header = f"{'Reranker':<16} {'Recall':>7} {'MRR':>7} {'Precision@k':>12}"
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        if r.get("error"):
            print(f"{r['variant']:<16} {'— skipped: ' + r['error'][:40]}")
            continue
        prec = "n/a" if r["precision"] is None else f"{r['precision']:.3f}"
        print(f"{r['variant']:<16} {r['recall']:>7.2f} {r['mrr']:>7.3f} {prec:>12}")
    ok = [r for r in results if not r.get("error")]
    if ok:
        best = max(ok, key=lambda r: (r["mrr"], r["recall"]))
        print(f"\nBest (MRR, then recall): {best['variant']} "
              f"(MRR={best['mrr']:.3f}, recall={best['recall']:.2f})")


def cmd_answers(args: argparse.Namespace) -> None:
    """Experiment 8: end-to-end ANSWER quality (faithfulness + correctness)."""
    import os

    from dotenv import load_dotenv

    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set — answer generation + judging need it. Add it to .env.")
        return

    from rag_lab.eval.diagnostics import run_answer_experiment

    golden = load_golden()
    recipes = [r.strip() for r in args.recipes.split(",") if r.strip()]
    n = min(args.n_questions, len(golden))
    print(
        f"Experiment 8 — Answer quality (RAGAS-style)   recipes={recipes}, "
        f"final_k={args.final_k}, first {n} of {len(golden)} golden Qs, judge=gpt-4o\n"
        f"(faithfulness = answer claims grounded in context; correctness = matches ground truth)\n"
    )
    results = run_answer_experiment(
        args.papers_dir, golden,
        recipes=recipes, final_k=args.final_k, n_questions=n,
        progress=lambda m: print(f"  …recipe={m}…", flush=True),
    )

    header = f"{'Recipe':<12} {'Answered':>9} {'Faithfulness':>13} {'Correctness':>12}"
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        fa = "n/a" if r["faithfulness"] is None else f"{r['faithfulness']:.3f} (n={r['n_faith']})"
        co = "n/a" if r["correctness"] is None else f"{r['correctness']:.3f}"
        print(f"{r['recipe']:<12} {r['answered']:>9} {fa:>13} {co:>12}")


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

    sub_p = sub.add_parser("parser", help="Experiment 1: compare PDF parsers (fixed baseline)")
    sub_p.add_argument("--chunker", default="recursive", choices=list(CHUNKERS.keys()))
    sub_p.add_argument("-k", type=int, default=5)
    sub_p.set_defaults(func=cmd_parser)

    sub_e = sub.add_parser("embed", help="Experiment 3: compare embedding models (fixed baseline)")
    sub_e.add_argument("--chunker", default="recursive", choices=list(CHUNKERS.keys()))
    sub_e.add_argument("--models", default="", help="comma-separated keys (default: all)")
    sub_e.add_argument("-k", type=int, default=5)
    sub_e.set_defaults(func=cmd_embed)

    sub_ck = sub.add_parser("chunker", help="Experiment 2: chunker × size sweep under a chosen embedder")
    sub_ck.add_argument("--embedder", default="mpnet", help="embedder key (default: mpnet)")
    sub_ck.add_argument("--sizes", default="400,800,1200")
    sub_ck.add_argument("--no-semantic", action="store_true", help="skip the slow semantic chunker")
    sub_ck.add_argument("-k", type=int, default=5)
    sub_ck.set_defaults(func=cmd_chunker)

    sub_j = sub.add_parser("judge", help="Experiment 4: LLM-judged context precision for key configs")
    sub_j.add_argument("-k", type=int, default=5)
    sub_j.set_defaults(func=cmd_judge)

    sub_r = sub.add_parser("rerank", help="Experiment 5: cross-encoder reranking vs plain retrieval")
    sub_r.add_argument("--retrieve-k", type=int, default=20, help="candidate pool size before reranking")
    sub_r.add_argument("--no-judge", action="store_true", help="skip LLM context-precision (no API cost)")
    sub_r.set_defaults(func=cmd_rerank)

    sub_h = sub.add_parser("hybrid", help="Experiment 6: BM25 + dense hybrid (RRF) vs dense-only")
    sub_h.add_argument("--retrieve-k", type=int, default=20, help="candidate pool size per retriever")
    sub_h.add_argument("--final-k", type=int, default=3, help="final hits scored")
    sub_h.add_argument("--no-judge", action="store_true", help="skip LLM context-precision (no API cost)")
    sub_h.set_defaults(func=cmd_hybrid)

    sub_rr = sub.add_parser("reranker", help="Experiment 7: compare rerankers on fixed hybrid retrieval")
    sub_rr.add_argument("--rerankers", default="none,cross-encoder,cohere",
                        help="comma-separated: none, cross-encoder, cohere")
    sub_rr.add_argument("--retrieve-k", type=int, default=20)
    sub_rr.add_argument("--final-k", type=int, default=3)
    sub_rr.add_argument("--no-judge", action="store_true", help="skip LLM context-precision (no API cost)")
    sub_rr.set_defaults(func=cmd_reranker)

    sub_a = sub.add_parser("answers", help="Experiment 8: end-to-end answer quality (faithfulness + correctness)")
    sub_a.add_argument("--recipes", default="default,best", help="comma-separated: default, best")
    sub_a.add_argument("--final-k", type=int, default=3)
    sub_a.add_argument("--n-questions", type=int, default=20, help="how many golden Qs to judge (cost control)")
    sub_a.set_defaults(func=cmd_answers)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
