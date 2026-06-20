"""LLM-as-judge for retrieval relevance (RAGAS-style context precision).

The keyword recall@k metric is brittle (RAG_LESSONS.md Lesson 7): it inflates
scores on surface-level word overlap and can't tell whether a retrieved chunk
actually *helps answer* the question. This module asks an LLM to make that
judgement directly — the same idea as RAGAS context precision.

Kept separate from `rag_lab.llm.openai_client`: that module owns answer
*generation*; this one owns *evaluation*. Both degrade gracefully to None when
no `OPENAI_API_KEY` is set, so the rest of the pipeline still runs.
"""

from __future__ import annotations

import os

from rag_lab.types import Hit

# Cap on how many golden queries get judged per cell. The full sweep can issue
# ~20 questions × k passages × (chunkers × sizes) calls; this constant exists so
# a future change can subsample without touching call sites.
JUDGE_MAX_QUERIES = 20

JUDGE_SYSTEM = (
    "You are a strict retrieval-relevance grader. Given a question and a single "
    "retrieved passage, decide whether the passage contains information that "
    "helps answer the question. Reply with exactly '1' (relevant) or '0' (not "
    "relevant). Output only that single digit, nothing else."
)

JUDGE_USER_TEMPLATE = "Question: {question}\n\nPassage:\n{passage}\n\nRelevant (1 or 0)?"


def judge_relevance(
    question: str,
    passage: str,
    *,
    model: str = "gpt-4o",
    temperature: float = 0.0,
) -> int | None:
    """Return 1 (relevant) / 0 (not), or None if no key / openai missing / call fails."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        import openai
    except ImportError:
        return None

    try:
        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": JUDGE_USER_TEMPLATE.format(
                    question=question, passage=passage[:4000]
                )},
            ],
            temperature=temperature,
            max_tokens=1,
        )
    except Exception:
        return None

    content = (response.choices[0].message.content or "").strip()
    return 1 if content.startswith("1") else 0


def context_precision_at_k(
    question: str,
    hits: list[Hit],
    *,
    k: int = 5,
    model: str = "gpt-4o",
) -> float | None:
    """Fraction of the top-k retrieved passages judged relevant to the question.

    Returns None (cheaply skipping the rest) if judging is unavailable — the
    first call short-circuits on a missing key, so no further calls are made.
    """
    top = hits[:k]
    if not top:
        return None

    relevant = 0
    for h in top:
        verdict = judge_relevance(question, h["text"], model=model)
        if verdict is None:
            return None
        relevant += verdict
    return relevant / len(top)
