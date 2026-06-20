"""Cross-encoder reranking — the precision second stage.

Bi-encoder retrieval (the vector stores) embeds query and chunk separately, so
it's fast but coarse: it gets the right chunk into the top-N but orders it poorly.
A cross-encoder scores each (query, chunk) pair *jointly* with full attention —
far more accurate, but too slow to run over the whole corpus. So we retrieve a
wide candidate set cheaply, then rerank just those candidates here.

Reranking only reorders what retrieval already found: it raises precision/MRR,
never recall (the answer must already be in the candidate set).
"""

from __future__ import annotations

import os
import time

from rag_lab.types import Hit

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
COHERE_MODEL = "rerank-v3.5"


class CrossEncoderReranker:
    """Lazily loads a sentence-transformers CrossEncoder; reorders hits by relevance."""

    def __init__(self, model_id: str = DEFAULT_MODEL):
        self.model_id = model_id
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_id)
        return self._model

    def rerank(self, query: str, hits: list[Hit], top_n: int = 5) -> list[Hit]:
        """Re-score (query, chunk) pairs jointly and return the top_n by that score.

        The bi-encoder cosine is preserved as `score` (so callers/UI keep the
        familiar 0–1 similarity); the cross-encoder logit is added as
        `rerank_score`, and ordering is by that logit.
        """
        if not hits:
            return []
        pairs = [(query, h["text"]) for h in hits]
        scores = self._get_model().predict(pairs)
        order = sorted(range(len(hits)), key=lambda i: float(scores[i]), reverse=True)
        out: list[Hit] = []
        for i in order[:top_n]:
            h = dict(hits[i])
            h["rerank_score"] = float(scores[i])
            out.append(h)
        return out


class CohereReranker:
    """Hosted Cohere reranker (rerank-v3.5) — a large, instruction-tuned model that
    handles long technical passages, vs the small local MS-MARCO cross-encoder.

    Same contract as CrossEncoderReranker: preserves the bi-encoder cosine as
    `score`, adds Cohere's relevance as `rerank_score`, orders by that. Needs
    COHERE_API_KEY; raises a clear error if missing so experiments fail loudly
    rather than silently falling back.
    """

    def __init__(self, model_id: str = COHERE_MODEL):
        self.model_id = model_id
        self._client = None

    def _get_client(self):
        if self._client is None:
            api_key = os.environ.get("COHERE_API_KEY")
            if not api_key:
                raise RuntimeError("COHERE_API_KEY not set — add it to .env to use the Cohere reranker.")
            import cohere

            self._client = cohere.ClientV2(api_key=api_key)
        return self._client

    def rerank(self, query: str, hits: list[Hit], top_n: int = 5) -> list[Hit]:
        if not hits:
            return []
        resp = self._rerank_with_backoff(query, [h["text"] for h in hits], min(top_n, len(hits)))
        out: list[Hit] = []
        for r in resp.results:
            h = dict(hits[r.index])
            h["rerank_score"] = float(r.relevance_score)
            out.append(h)
        return out

    def _rerank_with_backoff(self, query: str, documents: list[str], top_n: int,
                             *, max_retries: int = 6):
        """Call Cohere, retrying on rate-limit (429) with exponential backoff.

        Trial keys cap rerank at ~10 req/min, so a batch benchmark trips the limit;
        backing off (10s, 20s, 40s, capped 60s) waits out the window. Transient
        429s happen on paid keys too, so this is the right production behavior.
        """
        import cohere

        client = self._get_client()
        delay = 10.0
        for attempt in range(max_retries + 1):
            try:
                return client.rerank(
                    model=self.model_id, query=query, documents=documents, top_n=top_n,
                )
            except cohere.TooManyRequestsError:
                if attempt == max_retries:
                    raise
                time.sleep(min(delay, 60.0))
                delay *= 2


_rerankers: dict[str, object] = {}


def get_reranker(kind: str = "cross-encoder"):
    """Shared reranker singleton by kind ('cross-encoder' | 'cohere').

    Avoids reloading the local cross-encoder / re-creating the Cohere client.
    """
    if kind not in _rerankers:
        if kind == "cohere":
            _rerankers[kind] = CohereReranker()
        elif kind == "cross-encoder":
            _rerankers[kind] = CrossEncoderReranker()
        else:
            raise ValueError(f"unknown reranker kind: {kind!r}")
    return _rerankers[kind]
