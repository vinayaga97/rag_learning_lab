"""LLM-as-judge for the *answer* side of RAG (RAGAS-style).

Every other metric in this lab grades retrieval — did we fetch the right chunks?
None of them check the thing that actually matters: is the final generated answer
correct and grounded? This module closes that loop with two RAGAS metrics:

* faithfulness     — break the answer into atomic claims, check each is supported
                     by the retrieved context. Catches hallucination (claims the
                     model invented that aren't in the context).
* answer_correctness — does the answer actually answer the question, consistent
                     with the golden evidence (ground truth)?

Both degrade to None when no OPENAI_API_KEY is set, like judge.py / openai_client,
so the rest of the pipeline still runs offline.
"""

from __future__ import annotations

import json
import os

FAITHFULNESS_SYSTEM = (
    "You are a strict faithfulness grader for a RAG system. You are given an ANSWER "
    "and the CONTEXT it was generated from. Break the answer into atomic factual "
    "claims, then for each claim decide whether it is directly supported by (inferable "
    "from) the context. Hedging like 'I don't know' or restating the question is NOT a "
    "factual claim. Respond ONLY with JSON of the form "
    '{"claims": [{"claim": "...", "supported": true}, ...]}. '
    "If the answer makes no verifiable factual claims, respond with {\"claims\": []}."
)

CORRECTNESS_SYSTEM = (
    "You are a strict answer-correctness grader. You are given a QUESTION, a reference "
    "GROUND-TRUTH fact, and a candidate ANSWER. Decide how well the answer answers the "
    "question and matches the ground truth. Respond ONLY with JSON of the form "
    '{"verdict": "correct|partial|incorrect", "reason": "..."}. '
    "'correct' = states the ground-truth fact and answers the question; "
    "'partial' = related but incomplete, hedged, or imprecise; "
    "'incorrect' = wrong, or fails to state the fact."
)

_CORRECTNESS_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def _chat_json(system: str, user: str, *, model: str, max_tokens: int = 600) -> dict | None:
    """Single chat call constrained to JSON; None if no key / openai missing / failure."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        import openai
    except ImportError:
        return None
    try:
        client = openai.OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content or "{}")
    except Exception:
        return None


def faithfulness(answer: str, context: str, *, model: str = "gpt-4o") -> float | None:
    """Fraction of the answer's atomic claims supported by the context (1.0 = fully
    grounded). None if judging is unavailable OR the answer has no factual claims
    (faithfulness is undefined there — exclude rather than reward)."""
    if not answer or not answer.strip():
        return None
    user = f"CONTEXT:\n{context[:8000]}\n\nANSWER:\n{answer}"
    data = _chat_json(FAITHFULNESS_SYSTEM, user, model=model)
    if data is None:
        return None
    claims = data.get("claims") or []
    if not claims:
        return None
    supported = sum(1 for c in claims if c.get("supported"))
    return supported / len(claims)


def answer_correctness(
    question: str, answer: str, evidence: str, *, model: str = "gpt-4o"
) -> float | None:
    """1.0 correct / 0.5 partial / 0.0 incorrect, judged against the golden evidence.
    None if judging is unavailable or the verdict can't be parsed."""
    if not answer or not answer.strip():
        return 0.0  # an empty answer is simply incorrect
    user = (
        f"QUESTION: {question}\n\nGROUND-TRUTH fact: {evidence}\n\nANSWER:\n{answer}"
    )
    data = _chat_json(CORRECTNESS_SYSTEM, user, model=model)
    if data is None:
        return None
    return _CORRECTNESS_SCORE.get(str(data.get("verdict", "")).lower())
