"""Hybrid retrieval: lexical BM25 + dense vectors, fused by Reciprocal Rank Fusion.

Dense (nomic) and BM25 fail in opposite ways. Dense embeddings capture *meaning*
but blur exact rare tokens — acronyms, model names, numbers (`FAISS`, `gpt-3.5`,
`top-K`, `label smoothing`). BM25 is pure lexical TF-IDF: it nails those exact
tokens but is blind to paraphrase. Fusing them recovers both.

Why RRF and not score-addition? A cosine score lives in [0, 1]; a BM25 score is
unbounded (0–30+). Adding them lets BM25's scale dominate arbitrarily — the same
"scales aren't comparable across systems" trap as cross-model cosine. RRF throws
the raw scores away and fuses by *rank*: a chunk ranked r by a retriever
contributes 1/(C + r). Rank #1 from either side gets a big, bounded boost;
appearing high in both is best. One parameter (C≈60), no scale tuning.

BM25 is implemented here from scratch (Okapi BM25) to stay dependency-free and
keep the math inspectable — the corpus is a few hundred chunks, so the naive
per-term scan is plenty fast.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import faiss
import numpy as np

from rag_lab.types import Chunk, Hit

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens. `top-K` → [top, k]; `gpt-3.5` → [gpt, 3, 5].

    The query is tokenized the same way, so exact technical terms line up on both
    sides regardless of surrounding punctuation/case.
    """
    return _TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25 over a fixed corpus of pre-tokenized documents.

    k1 controls term-frequency saturation; b controls length normalization
    (the standard 1.5 / 0.75 defaults).
    """

    def __init__(self, corpus_tokens: list[list[str]], *, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = len(corpus_tokens)
        self.doc_len = [len(d) for d in corpus_tokens]
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.tf: list[Counter] = [Counter(d) for d in corpus_tokens]
        df: Counter = Counter()
        for d in corpus_tokens:
            df.update(set(d))
        # idf with the +0.5 smoothing; max(…, 0) guards the rare term-in-most-docs case.
        self.idf = {
            t: max(math.log(1.0 + (self.n - n_t + 0.5) / (n_t + 0.5)), 0.0)
            for t, n_t in df.items()
        }

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        """BM25 score of every document for the query (length == corpus size)."""
        out = np.zeros(self.n, dtype="float32")
        for t in query_tokens:
            idf = self.idf.get(t)
            if not idf:
                continue
            for i in range(self.n):
                f = self.tf[i].get(t, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * self.doc_len[i] / self.avgdl)
                out[i] += idf * (f * (self.k1 + 1.0)) / denom
        return out


def build_bm25(chunks: list[Chunk]) -> BM25:
    return BM25([tokenize(c["text"]) for c in chunks])


def _dense_ranking(store, query_embedding: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Top-k (chunk_index, cosine) straight from the FAISS index, so we keep the
    chunk indices RRF needs (store.search drops them, returning text only)."""
    q = np.array([query_embedding], dtype="float32")
    faiss.normalize_L2(q)
    scores, idx = store.index.search(q, k)
    return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]


def _ranks_from_scores(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Top-k (index, score) by descending score."""
    if k >= len(scores):
        order = np.argsort(-scores)
    else:
        # argpartition for the top-k, then sort just those.
        part = np.argpartition(-scores, k)[:k]
        order = part[np.argsort(-scores[part])]
    return [(int(i), float(scores[i])) for i in order]


def reciprocal_rank_fusion(
    dense: list[tuple[int, float]],
    sparse: list[tuple[int, float]],
    *,
    c: int = 60,
) -> list[tuple[int, float]]:
    """Fuse two ranked lists of (chunk_index, _) by RRF. Returns (index, rrf_score)
    sorted best-first. A chunk's score sums 1/(c + rank) over the lists it appears in."""
    fused: dict[int, float] = {}
    for ranked in (dense, sparse):
        for rank, (idx, _score) in enumerate(ranked):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (c + rank)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


def hybrid_search(
    store,
    chunks: list[Chunk],
    bm25: BM25,
    query: str,
    query_embedding: np.ndarray,
    *,
    k: int = 5,
    retrieve_k: int = 20,
    c: int = 60,
) -> list[Hit]:
    """Retrieve top-`retrieve_k` from dense and BM25 independently, fuse by RRF,
    return the top-`k` Hits.

    `store` must be a FaissStore whose chunk order matches `chunks` / `bm25`
    (true when both were built from the same chunk list). Each Hit carries the
    dense cosine as `score` (0.0 for BM25-only hits) and the fused `rrf_score`.
    """
    dense = _dense_ranking(store, query_embedding, retrieve_k)
    sparse = _ranks_from_scores(bm25.scores(tokenize(query)), retrieve_k)
    cosine = {idx: s for idx, s in dense}

    out: list[Hit] = []
    for idx, rrf in reciprocal_rank_fusion(dense, sparse, c=c)[:k]:
        ch = chunks[idx]
        out.append({
            "text": ch["text"],
            "metadata": dict(ch["metadata"]),
            "score": cosine.get(idx, 0.0),
            "rrf_score": rrf,
        })
    return out
