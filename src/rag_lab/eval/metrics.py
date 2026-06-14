"""Retrieval evaluation metrics: recall@k, MRR."""

from __future__ import annotations

from typing import Callable

import numpy as np

from rag_lab.stores.base import VectorStore
from rag_lab.types import GoldenItem, Hit


def recall_at_k(results: list[Hit], evidence: str, k: int = 5) -> float:
    """1.0 if the evidence substring appears in any of the top-k results."""
    for r in results[:k]:
        if evidence.lower() in r["text"].lower():
            return 1.0
    return 0.0


def reciprocal_rank(results: list[Hit], evidence: str, k: int = 5) -> float:
    """1/rank of the first chunk containing the evidence; 0 if never found."""
    for i, r in enumerate(results[:k]):
        if evidence.lower() in r["text"].lower():
            return 1.0 / (i + 1)
    return 0.0


def evaluate_store(
    store: VectorStore,
    query_embedding_fn: Callable[[str], np.ndarray],
    golden: list[GoldenItem],
    k: int = 5,
) -> dict[str, float]:
    recalls: list[float] = []
    mrrs: list[float] = []
    for item in golden:
        qe = query_embedding_fn(item["question"])
        results = store.search(qe, k=k)
        recalls.append(recall_at_k(results, item["evidence"], k))
        mrrs.append(reciprocal_rank(results, item["evidence"], k))
    return {
        f"recall@{k}": sum(recalls) / len(recalls) if recalls else 0.0,
        "mrr": sum(mrrs) / len(mrrs) if mrrs else 0.0,
    }
