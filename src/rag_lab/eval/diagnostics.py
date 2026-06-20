"""Chunking-efficacy diagnostics.

Answers "which chunking strategy / chunk size actually works, and why is the
retrieved context low-scoring and irrelevant?" by measuring three families of
signals per (chunker, chunk_size) cell:

1. INTRINSIC (no queries, fast) — size in chars AND tokens, the share of chunks
   that exceed the embedder's 384 word-piece limit (silent truncation, Lesson 6),
   and adjacent-chunk redundancy.
2. RETRIEVAL (golden questions) — recall@k and MRR (reused from eval.metrics),
   the cosine score *distribution* (quantifies the "low scores" symptom), and the
   dead-chunk share (chunks never retrieved by any query).
3. JUDGE (optional, LLM) — RAGAS-style context precision@k, the direct measure
   of "are these chunks relevant?". Skipped with no API key.

Deliberately FAISS-only and single-store: recall is store-independent here
(see the Vector DB Comparison tab), so sweeping stores would only add cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from rag_lab.embed.sentence_transformer import embed_queries, embed_texts, get_model
from rag_lab.eval.judge import context_precision_at_k
from rag_lab.eval.metrics import recall_at_k, reciprocal_rank
from rag_lab.experiment import chunk_pages, chunk_stats, index_chunks
from rag_lab.registry import CHUNKERS
from rag_lab.types import Chunk, GoldenItem, Page

TOKEN_LIMIT = 384  # all-mpnet-base-v2 tokenizer model_max_length


@dataclass
class IntrinsicStats:
    chunker: str
    chunk_size: int
    count: int
    avg_chars: float
    std_chars: float
    max_chars: int
    avg_tokens: float
    median_tokens: float
    max_tokens: int
    pct_over_limit: float  # % of chunks exceeding TOKEN_LIMIT (truncation risk)
    adjacent_redundancy: float


@dataclass
class RetrievalStats:
    chunker: str
    chunk_size: int
    recall_at_k: float
    mrr: float
    mean_top1_score: float
    median_top1_score: float
    mean_topk_score: float
    median_topk_score: float
    dead_chunk_pct: float
    # Oracle ceiling: best achievable question↔evidence-chunk similarity,
    # independent of retrieval. Defaults let callers that don't compute it
    # (e.g. the chunk-size sweep) leave these untouched.
    oracle_ceiling: float = 0.0
    evidence_found_pct: float = 0.0


@dataclass
class JudgeStats:
    chunker: str
    chunk_size: int
    context_precision_at_k: float | None  # None when no API key
    judged_queries: int


@dataclass
class DiagnosticRow:
    chunker: str
    chunk_size: int
    intrinsic: IntrinsicStats
    retrieval: RetrievalStats
    judge: JudgeStats | None


def token_lengths(texts: list[str]) -> list[int]:
    """Exact word-piece counts via the embedding model's tokenizer."""
    tokenizer = get_model().tokenizer
    encoded = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    return [len(ids) for ids in encoded]


def adjacent_redundancy(embeddings: np.ndarray) -> float:
    """Mean cosine between consecutive chunk embeddings (already L2-normalized)."""
    if embeddings is None or len(embeddings) < 2:
        return 0.0
    sims = [float(np.dot(embeddings[i], embeddings[i + 1])) for i in range(len(embeddings) - 1)]
    return float(np.mean(sims))


def compute_intrinsic(
    chunker: str,
    chunk_size: int,
    chunks: list[Chunk],
    embeddings: np.ndarray,
    *,
    char_stats,
    token_limit: int = TOKEN_LIMIT,
) -> IntrinsicStats:
    toks = token_lengths([c["text"] for c in chunks]) or [0]
    over = sum(1 for t in toks if t > token_limit)
    return IntrinsicStats(
        chunker=chunker,
        chunk_size=chunk_size,
        count=char_stats.count,
        avg_chars=char_stats.avg_size,
        std_chars=char_stats.std_size,
        max_chars=char_stats.max_size,
        avg_tokens=float(np.mean(toks)),
        median_tokens=float(np.median(toks)),
        max_tokens=int(max(toks)),
        pct_over_limit=100.0 * over / len(toks),
        adjacent_redundancy=adjacent_redundancy(embeddings),
    )


def oracle_ceiling(
    golden: list[GoldenItem],
    chunks: list[Chunk],
    chunk_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
) -> tuple[float, float]:
    """Best achievable similarity if retrieval were perfect.

    For each golden question, find the chunk(s) whose text contains the evidence
    substring (same matching idiom as metrics.recall_at_k) and take the max
    cosine to the question. Averaged over all questions; questions whose evidence
    appears in NO chunk contribute 0 — that is how parser/chunker garbling of the
    evidence text surfaces. Returns (mean_oracle, % questions with evidence found).
    """
    oracles: list[float] = []
    found = 0
    for i, item in enumerate(golden):
        ev = item["evidence"].lower()
        sims = [
            float(np.dot(query_embeddings[i], chunk_embeddings[j]))
            for j, c in enumerate(chunks)
            if ev in c["text"].lower()
        ]
        if sims:
            found += 1
            oracles.append(max(sims))
        else:
            oracles.append(0.0)
    mean_oracle = float(np.mean(oracles)) if oracles else 0.0
    found_pct = 100.0 * found / len(golden) if golden else 0.0
    return mean_oracle, found_pct


def compute_retrieval(
    chunker: str,
    chunk_size: int,
    store,
    golden: list[GoldenItem],
    n_chunks: int,
    *,
    k: int = 5,
    query_embeddings: np.ndarray | None = None,
) -> RetrievalStats:
    recalls: list[float] = []
    mrrs: list[float] = []
    top1_scores: list[float] = []
    topk_scores: list[float] = []
    retrieved_texts: set[str] = set()

    for i, item in enumerate(golden):
        qe = query_embeddings[i] if query_embeddings is not None else embed_queries([item["question"]])[0]
        hits = store.search(qe, k=k)
        recalls.append(recall_at_k(hits, item["evidence"], k=k))
        mrrs.append(reciprocal_rank(hits, item["evidence"], k=k))
        if hits:
            top1_scores.append(float(hits[0]["score"]))
            for h in hits:
                topk_scores.append(float(h["score"]))
                retrieved_texts.add(h["text"])

    dead_pct = 100.0 * (1.0 - len(retrieved_texts) / n_chunks) if n_chunks else 0.0
    return RetrievalStats(
        chunker=chunker,
        chunk_size=chunk_size,
        recall_at_k=float(np.mean(recalls)) if recalls else 0.0,
        mrr=float(np.mean(mrrs)) if mrrs else 0.0,
        mean_top1_score=float(np.mean(top1_scores)) if top1_scores else 0.0,
        median_top1_score=float(np.median(top1_scores)) if top1_scores else 0.0,
        mean_topk_score=float(np.mean(topk_scores)) if topk_scores else 0.0,
        median_topk_score=float(np.median(topk_scores)) if topk_scores else 0.0,
        dead_chunk_pct=dead_pct,
    )


def compute_judge(
    chunker: str,
    chunk_size: int,
    store,
    golden: list[GoldenItem],
    *,
    k: int = 5,
    query_embeddings: np.ndarray | None = None,
    model: str = "gpt-4o",
    max_queries: int | None = None,
) -> JudgeStats:
    from rag_lab.eval.judge import JUDGE_MAX_QUERIES

    limit = max_queries if max_queries is not None else JUDGE_MAX_QUERIES
    subset = golden[:limit]
    precisions: list[float] = []
    for i, item in enumerate(subset):
        qe = query_embeddings[i] if query_embeddings is not None else embed_queries([item["question"]])[0]
        hits = store.search(qe, k=k)
        p = context_precision_at_k(item["question"], hits, k=k, model=model)
        if p is None:  # no key / unavailable — stop cheaply
            return JudgeStats(chunker, chunk_size, None, 0)
        precisions.append(p)
    return JudgeStats(
        chunker=chunker,
        chunk_size=chunk_size,
        context_precision_at_k=float(np.mean(precisions)) if precisions else None,
        judged_queries=len(precisions),
    )


def run_cell(
    chunker: str,
    pages: list[Page],
    golden: list[GoldenItem],
    *,
    chunk_size: int,
    k: int = 5,
    store_name: str = "faiss",
    use_judge: bool = False,
    query_embeddings: np.ndarray | None = None,
    judge_model: str = "gpt-4o",
    compute_oracle: bool = False,
    embedder=None,
) -> DiagnosticRow | None:
    """Chunk → embed (once) → index → measure one (chunker, chunk_size) cell.

    `embedder` (an embed.models.Embedder) overrides the default mpnet model; when
    set, `query_embeddings` must be produced by the SAME embedder.
    """
    chunks, elapsed = chunk_pages(chunker, pages, chunk_size=chunk_size)
    if not chunks:
        return None

    texts = [c["text"] for c in chunks]
    embeddings = embedder.embed_passages(texts) if embedder is not None else embed_texts(texts)
    cstats = chunk_stats(chunker, chunks, elapsed)
    intrinsic = compute_intrinsic(chunker, chunk_size, chunks, embeddings, char_stats=cstats)

    store, _ = index_chunks(store_name, chunks, embeddings, collection=f"diag-{chunker}-{chunk_size}")
    retrieval = compute_retrieval(
        chunker, chunk_size, store, golden, len(chunks), k=k, query_embeddings=query_embeddings
    )
    if compute_oracle and query_embeddings is not None:
        retrieval.oracle_ceiling, retrieval.evidence_found_pct = oracle_ceiling(
            golden, chunks, embeddings, query_embeddings
        )

    judge = None
    if use_judge:
        judge = compute_judge(
            chunker, chunk_size, store, golden, k=k,
            query_embeddings=query_embeddings, model=judge_model,
        )

    return DiagnosticRow(chunker, chunk_size, intrinsic, retrieval, judge)


def run_sweep(
    pages: list[Page],
    golden: list[GoldenItem],
    *,
    chunk_sizes: tuple[int, ...] | list[int] = (400, 800, 1200),
    chunkers: list[str] | None = None,
    k: int = 5,
    store_name: str = "faiss",
    use_judge: bool = False,
    judge_model: str = "gpt-4o",
    embedder=None,
    compute_oracle: bool = False,
    progress: Callable[[str], None] | None = None,
) -> list[DiagnosticRow]:
    """Diagnose every (chunker, chunk_size) cell. Golden query embeddings are
    computed once and reused across all cells.

    `embedder` (an embed.models.Embedder) overrides the default mpnet model;
    queries are embedded with the SAME embedder so passage/query spaces match.
    """
    chunkers = chunkers or list(CHUNKERS.keys())
    questions = [g["question"] for g in golden]
    query_embeddings = embedder.embed_queries(questions) if embedder is not None else embed_queries(questions)

    rows: list[DiagnosticRow] = []
    for cname in chunkers:
        for size in chunk_sizes:
            if progress:
                progress(f"{cname} @ {size} chars…")
            row = run_cell(
                cname, pages, golden, chunk_size=int(size), k=k, store_name=store_name,
                use_judge=use_judge, query_embeddings=query_embeddings, judge_model=judge_model,
                embedder=embedder, compute_oracle=compute_oracle,
            )
            if row is not None:
                rows.append(row)
    return rows


def run_parser_experiment(
    papers_dir: str,
    golden: list[GoldenItem],
    *,
    parsers: tuple[str, ...] | list[str] = ("pypdf", "pymupdf", "pdfplumber"),
    chunker: str = "recursive",
    chunk_size: int = 800,
    k: int = 5,
    progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """Experiment 1: vary only the PDF parser, holding chunker/size/embedder fixed.

    Embedding model is constant, so cosine scores ARE comparable across parsers.
    Returns one dict per parser with char count + the cell's DiagnosticRow.
    """
    from rag_lab.ingest.pdf_loader import load_all_pdfs

    query_embeddings = embed_queries([g["question"] for g in golden])
    results: list[dict] = []
    for parser in parsers:
        if progress:
            progress(f"parser={parser}…")
        pages = load_all_pdfs(papers_dir, parser=parser)
        chars = sum(len(p["page_content"]) for p in pages)
        row = run_cell(
            chunker, pages, golden, chunk_size=chunk_size, k=k,
            query_embeddings=query_embeddings, compute_oracle=True,
        )
        results.append({"parser": parser, "chars": chars, "pages": len(pages), "row": row})
    return results


def run_embedding_experiment(
    papers_dir: str,
    golden: list[GoldenItem],
    *,
    model_keys: tuple[str, ...] | list[str] | None = None,
    parser: str = "pypdf",
    chunker: str = "recursive",
    chunk_size: int = 800,
    k: int = 5,
    progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """Experiment 3: vary only the embedding model, holding parser/chunker/size fixed.

    Cosine scores are NOT comparable across models — compare recall / MRR / oracle.
    Returns one dict per model with its dim + the cell's DiagnosticRow.
    """
    from rag_lab.embed.models import DEFAULT_MODELS, get_embedder
    from rag_lab.ingest.pdf_loader import load_all_pdfs

    keys = list(model_keys) if model_keys else list(DEFAULT_MODELS)
    pages = load_all_pdfs(papers_dir, parser=parser)

    results: list[dict] = []
    for key in keys:
        if progress:
            progress(f"embedder={key}…")
        embedder = get_embedder(key)
        query_embeddings = embedder.embed_queries([g["question"] for g in golden])
        row = run_cell(
            chunker, pages, golden, chunk_size=chunk_size, k=k,
            query_embeddings=query_embeddings, compute_oracle=True, embedder=embedder,
        )
        results.append({"model": key, "dim": embedder.cfg.dim, "row": row})
    return results


def run_rerank_experiment(
    papers_dir: str,
    golden: list[GoldenItem],
    *,
    embedder_key: str = "nomic",
    chunker: str = "section",
    chunk_size: int = 1200,
    retrieve_k: int = 20,
    final_ks: tuple[int, ...] = (5, 3),
    use_judge: bool = True,
    judge_model: str = "gpt-4o",
    judge_max: int = 20,
    progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """Experiment 5: retrieve-then-rerank vs plain retrieval, at several final-k.

    For each variant: retrieve (retrieve_k if reranking, else final_k), optionally
    rerank to final_k, then score recall/MRR over ALL golden Qs and LLM context
    precision over the first `judge_max`. Reranking reorders only — recall can't
    rise above the plain-retrieval@retrieve_k ceiling.
    """
    from rag_lab.embed.models import get_embedder
    from rag_lab.ingest.pdf_loader import load_all_pdfs
    from rag_lab.eval.judge import context_precision_at_k
    from rag_lab.rerank import CrossEncoderReranker

    pages = load_all_pdfs(papers_dir, parser="pypdf")
    embedder = get_embedder(embedder_key)
    chunks, _ = chunk_pages(chunker, pages, chunk_size=chunk_size)
    embeddings = embedder.embed_passages([c["text"] for c in chunks])
    store, _ = index_chunks("faiss", chunks, embeddings, collection="rerank-exp")
    query_embeddings = embedder.embed_queries([g["question"] for g in golden])
    reranker = CrossEncoderReranker()

    results: list[dict] = []
    for use_rr in (False, True):
        for fk in final_ks:
            label = f"rerank({retrieve_k}→{fk})" if use_rr else f"plain@{fk}"
            if progress:
                progress(label)
            recalls: list[float] = []
            mrrs: list[float] = []
            precisions: list[float] = []
            for i, item in enumerate(golden):
                hits = store.search(query_embeddings[i], k=retrieve_k if use_rr else fk)
                if use_rr:
                    hits = reranker.rerank(item["question"], hits, top_n=fk)
                recalls.append(recall_at_k(hits, item["evidence"], k=fk))
                mrrs.append(reciprocal_rank(hits, item["evidence"], k=fk))
                if use_judge and i < judge_max:
                    p = context_precision_at_k(item["question"], hits, k=fk, model=judge_model)
                    if p is not None:
                        precisions.append(p)
            results.append({
                "variant": label,
                "reranked": use_rr,
                "final_k": fk,
                "recall": float(np.mean(recalls)) if recalls else 0.0,
                "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
                "precision": float(np.mean(precisions)) if precisions else None,
            })
    return results


def run_hybrid_experiment(
    papers_dir: str,
    golden: list[GoldenItem],
    *,
    embedder_key: str = "nomic",
    chunker: str = "section",
    chunk_size: int = 1200,
    retrieve_k: int = 20,
    final_k: int = 3,
    rrf_c: int = 60,
    use_judge: bool = True,
    judge_model: str = "gpt-4o",
    judge_max: int = 20,
    progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """Experiment 6: does lexical BM25 fused with dense vectors beat dense alone?

    Five variants at the SAME final_k so recall/MRR/precision are directly
    comparable: dense-only, dense→rerank (the current shipped default), bm25-only,
    hybrid (dense+bm25 RRF), and hybrid→rerank. Diagnosis showed the residual
    misses are short exact tokens (FAISS, gpt-3.5, label smoothing) — BM25's
    home turf — so this isolates whether lexical signal closes that gap.
    """
    from rag_lab.embed.models import get_embedder
    from rag_lab.ingest.pdf_loader import load_all_pdfs
    from rag_lab.eval.judge import context_precision_at_k
    from rag_lab.hybrid import build_bm25, hybrid_search
    from rag_lab.rerank import CrossEncoderReranker

    pages = load_all_pdfs(papers_dir, parser="pypdf")
    embedder = get_embedder(embedder_key)
    chunks, _ = chunk_pages(chunker, pages, chunk_size=chunk_size)
    embeddings = embedder.embed_passages([c["text"] for c in chunks])
    store, _ = index_chunks("faiss", chunks, embeddings, collection="hybrid-exp")
    query_embeddings = embedder.embed_queries([g["question"] for g in golden])
    bm25 = build_bm25(chunks)
    reranker = CrossEncoderReranker()

    def dense(i, item):
        return store.search(query_embeddings[i], k=final_k)

    def dense_rerank(i, item):
        pool = store.search(query_embeddings[i], k=retrieve_k)
        return reranker.rerank(item["question"], pool, top_n=final_k)

    def bm25_only(i, item):
        from rag_lab.hybrid import tokenize, _ranks_from_scores
        ranked = _ranks_from_scores(bm25.scores(tokenize(item["question"])), final_k)
        return [{"text": chunks[j]["text"], "metadata": dict(chunks[j]["metadata"]), "score": s}
                for j, s in ranked]

    def hybrid(i, item):
        return hybrid_search(store, chunks, bm25, item["question"], query_embeddings[i],
                             k=final_k, retrieve_k=retrieve_k, c=rrf_c)

    def hybrid_rerank(i, item):
        pool = hybrid_search(store, chunks, bm25, item["question"], query_embeddings[i],
                             k=retrieve_k, retrieve_k=retrieve_k, c=rrf_c)
        return reranker.rerank(item["question"], pool, top_n=final_k)

    variants = [
        ("dense", dense),
        ("dense+rerank", dense_rerank),
        ("bm25", bm25_only),
        ("hybrid(rrf)", hybrid),
        ("hybrid+rerank", hybrid_rerank),
    ]

    results: list[dict] = []
    for name, fn in variants:
        if progress:
            progress(name)
        recalls: list[float] = []
        mrrs: list[float] = []
        precisions: list[float] = []
        for i, item in enumerate(golden):
            hits = fn(i, item)
            recalls.append(recall_at_k(hits, item["evidence"], k=final_k))
            mrrs.append(reciprocal_rank(hits, item["evidence"], k=final_k))
            if use_judge and i < judge_max:
                p = context_precision_at_k(item["question"], hits, k=final_k, model=judge_model)
                if p is not None:
                    precisions.append(p)
        results.append({
            "variant": name,
            "recall": float(np.mean(recalls)) if recalls else 0.0,
            "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
            "precision": float(np.mean(precisions)) if precisions else None,
        })
    return results


def run_reranker_experiment(
    papers_dir: str,
    golden: list[GoldenItem],
    *,
    embedder_key: str = "nomic",
    chunker: str = "section",
    chunk_size: int = 1200,
    retrieve_k: int = 20,
    final_k: int = 3,
    rrf_c: int = 60,
    rerankers: tuple[str, ...] | list[str] = ("none", "cross-encoder", "cohere"),
    use_judge: bool = True,
    judge_model: str = "gpt-4o",
    judge_max: int = 20,
    progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """Experiment 7: hold retrieval fixed at hybrid (RRF), vary ONLY the reranker.

    Diagnosis showed the reranker buries most residual misses, so this isolates
    whether a stronger reranker (Cohere rerank-v3.5) beats the small local
    MS-MARCO cross-encoder. 'none' = hybrid candidates passed straight through.
    A reranker that fails to load (e.g. missing COHERE_API_KEY) is skipped with
    an error note rather than aborting the sweep.
    """
    from rag_lab.embed.models import get_embedder
    from rag_lab.ingest.pdf_loader import load_all_pdfs
    from rag_lab.eval.judge import context_precision_at_k
    from rag_lab.hybrid import build_bm25, hybrid_search
    from rag_lab.rerank import get_reranker

    pages = load_all_pdfs(papers_dir, parser="pypdf")
    embedder = get_embedder(embedder_key)
    chunks, _ = chunk_pages(chunker, pages, chunk_size=chunk_size)
    embeddings = embedder.embed_passages([c["text"] for c in chunks])
    store, _ = index_chunks("faiss", chunks, embeddings, collection="reranker-exp")
    query_embeddings = embedder.embed_queries([g["question"] for g in golden])
    bm25 = build_bm25(chunks)

    results: list[dict] = []
    for kind in rerankers:
        if progress:
            progress(kind)
        reranker = None
        if kind != "none":
            try:
                reranker = get_reranker(kind)
            except Exception as e:  # missing key / package — skip, don't abort
                results.append({"variant": kind, "recall": None, "mrr": None,
                                "precision": None, "error": str(e)})
                continue

        recalls: list[float] = []
        mrrs: list[float] = []
        precisions: list[float] = []
        error = None
        for i, item in enumerate(golden):
            # Hybrid candidate pool (top retrieve_k), identical across rerankers.
            pool = hybrid_search(store, chunks, bm25, item["question"], query_embeddings[i],
                                 k=retrieve_k, retrieve_k=retrieve_k, c=rrf_c)
            if reranker is not None:
                try:
                    hits = reranker.rerank(item["question"], pool, top_n=final_k)
                except Exception as e:  # e.g. API error mid-run
                    error = str(e)
                    break
            else:
                hits = pool[:final_k]
            recalls.append(recall_at_k(hits, item["evidence"], k=final_k))
            mrrs.append(reciprocal_rank(hits, item["evidence"], k=final_k))
            if use_judge and i < judge_max:
                p = context_precision_at_k(item["question"], hits, k=final_k, model=judge_model)
                if p is not None:
                    precisions.append(p)
        if error is not None:
            results.append({"variant": kind, "recall": None, "mrr": None,
                            "precision": None, "error": error})
            continue
        results.append({
            "variant": kind,
            "recall": float(np.mean(recalls)) if recalls else 0.0,
            "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
            "precision": float(np.mean(precisions)) if precisions else None,
        })
    return results


def run_answer_experiment(
    papers_dir: str,
    golden: list[GoldenItem],
    *,
    recipes: tuple[str, ...] | list[str] = ("default", "best"),
    embedder_key: str = "nomic",
    chunker: str = "section",
    chunk_size: int = 1200,
    retrieve_k: int = 20,
    final_k: int = 3,
    n_questions: int = 20,
    model: str = "gpt-4o",
    progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """Experiment 8: end-to-end ANSWER quality (faithfulness + correctness).

    Closes the loop the retrieval metrics only proxied: retrieve → generate →
    grade the generated answer. Compares retrieval recipes by the quality of the
    answers they produce, not just the chunks they fetch:
      * 'default' — dense top-k → local cross-encoder  (the live shipped path)
      * 'best'    — hybrid (RRF) top-k → Cohere rerank (the benchmarked best)

    Both share nomic + section@1200 chunks, so only the retrieval/rerank stage
    differs. Needs OPENAI_API_KEY (generation + judges); 'best' also needs
    COHERE_API_KEY. Judges the first `n_questions` to bound cost.
    """
    from rag_lab.embed.models import get_embedder
    from rag_lab.eval.answer_quality import answer_correctness, faithfulness
    from rag_lab.hybrid import build_bm25, hybrid_search
    from rag_lab.ingest.pdf_loader import load_all_pdfs
    from rag_lab.llm.openai_client import generate
    from rag_lab.rerank import get_reranker

    pages = load_all_pdfs(papers_dir, parser="pypdf")
    embedder = get_embedder(embedder_key)
    chunks, _ = chunk_pages(chunker, pages, chunk_size=chunk_size)
    embeddings = embedder.embed_passages([c["text"] for c in chunks])
    store, _ = index_chunks("faiss", chunks, embeddings, collection="answer-exp")
    subset = golden[:n_questions]
    query_embeddings = embedder.embed_queries([g["question"] for g in subset])
    bm25 = build_bm25(chunks)

    def retrieve(recipe: str, i: int, item: GoldenItem):
        if recipe == "best":
            pool = hybrid_search(store, chunks, bm25, item["question"], query_embeddings[i],
                                 k=retrieve_k, retrieve_k=retrieve_k)
            return get_reranker("cohere").rerank(item["question"], pool, top_n=final_k)
        # default (shipped): dense pool → local cross-encoder
        pool = store.search(query_embeddings[i], k=retrieve_k)
        return get_reranker("cross-encoder").rerank(item["question"], pool, top_n=final_k)

    results: list[dict] = []
    for recipe in recipes:
        if progress:
            progress(recipe)
        faiths: list[float] = []
        corrects: list[float] = []
        answered = 0
        for i, item in enumerate(subset):
            hits = retrieve(recipe, i, item)
            context = "\n\n---\n\n".join(h["text"] for h in hits)
            answer = generate(item["question"], context, model=model)
            if answer is None:  # no key — abort this recipe cheaply
                break
            answered += 1
            f = faithfulness(answer, context, model=model)
            if f is not None:
                faiths.append(f)
            c = answer_correctness(item["question"], answer, item["evidence"], model=model)
            if c is not None:
                corrects.append(c)
        results.append({
            "recipe": recipe,
            "answered": answered,
            "faithfulness": float(np.mean(faiths)) if faiths else None,
            "correctness": float(np.mean(corrects)) if corrects else None,
            "n_faith": len(faiths),
            "n_correct": len(corrects),
        })
    return results
