"""Evaluation: test set, retrieval metrics, LLM-as-a-judge and judge validation."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Callable
from typing import Any

from pe_rag.config import EVAL_DIR
from pe_rag.generation import format_context
from pe_rag.llm import LLMClient
from pe_rag.vectorstore import SearchHit


def load_csv(name: str) -> list[dict[str, str]]:
    """Read a CSV file from ``data/eval`` and skip comment lines."""
    with (EVAL_DIR / name).open(encoding="utf-8", newline="") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    return list(csv.DictReader(lines))


def load_testset() -> list[dict[str, Any]]:
    """Load the test set; ``sources`` becomes a set of document IDs."""
    rows = load_csv("testset.csv")
    for row in rows:
        row["sources"] = {s.strip() for s in row["source_doc_ids"].split(";") if s.strip()}
    return rows


def ranked_doc_ids(hits: list[SearchHit]) -> list[str]:
    """Document IDs in rank order, each listed once (several chunks, one doc)."""
    return list(dict.fromkeys(h.doc_id for h in hits))


def hit_rate_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """1.0 if at least one relevant document is in the top ``k``, else 0.0."""
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Share of the relevant documents that appear in the top ``k``."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant document (0 if none is found)."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Normalised discounted cumulative gain with binary relevance."""
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(retrieved[:k], start=1)
        if doc_id in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


def superseded_first(retrieved: list[str], relevant: set[str]) -> float:
    """Return 1.0 if another revision of a relevant document ranks above all relevant ones.

    Recall cannot see this error: the current revision may be retrieved, but
    the superseded one above it is what the model reads first.
    """
    numbers = {doc.rsplit("-", 1)[0] for doc in relevant}
    for doc in retrieved:
        if doc in relevant:
            return 0.0
        if doc.rsplit("-", 1)[0] in numbers:
            return 1.0
    return 0.0


def evaluate_retrieval(
    search: Callable[[str], list[SearchHit]], testset: list[dict[str, Any]], k: int = 5
) -> list[dict[str, Any]]:
    """Run every answerable test question through ``search`` and score it.

    Args:
        search: Function that takes a question and returns ranked hits.
        testset: Rows from ``load_testset``.
        k: Cut-off for hit rate, recall and nDCG.

    Returns:
        One dictionary of metrics per question.
    """
    rows = []
    for item in testset:
        if not item["sources"]:
            continue  # unanswerable questions have no relevant documents
        retrieved = ranked_doc_ids(search(item["question"]))
        rows.append(
            {
                "id": item["id"],
                "question_type": item["question_type"],
                "hit_rate": hit_rate_at_k(retrieved, item["sources"], k),
                "recall": recall_at_k(retrieved, item["sources"], k),
                "mrr": reciprocal_rank(retrieved, item["sources"]),
                "ndcg": ndcg_at_k(retrieved, item["sources"], k),
                "superseded_first": superseded_first(retrieved[:k], item["sources"]),
                "retrieved": ";".join(retrieved[:k]),
            }
        )
    return rows


def mean(rows: list[dict[str, Any]], key: str) -> float:
    """Average of one metric over all rows."""
    return sum(r[key] for r in rows) / max(1, len(rows))


# The grades as a list of allowed values: every endpoint with structured output accepts
# an enum, while range keywords such as "minimum" are not supported everywhere.
_GRADE = {"type": "integer", "enum": [1, 2, 3, 4, 5]}
JUDGE_VERDICT = {
    "type": "object",
    "properties": {
        "faithfulness": _GRADE,
        "correctness": _GRADE,
        "rationale": {"type": "string"},
    },
    "required": ["faithfulness", "correctness", "rationale"],
    "additionalProperties": False,
}
# The response format of the Chat Completions API wraps the schema with a name.
JUDGE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {"name": "judge_verdict", "strict": True, "schema": JUDGE_VERDICT},
}

JUDGE_PROMPT = """You grade answers of an engineering assistant.
faithfulness: 5 = every statement is supported by the context, 1 = mostly unsupported.
correctness: 5 = matches the reference answer, 1 = contradicts or misses it.
An answer that correctly says the documents do not contain the information is
correct when the reference answer says so too. Reply with JSON only."""


def judge_answer(
    question: str, answer: str, reference: str, hits: list[SearchHit], llm: LLMClient
) -> dict[str, Any]:
    """Grade one answer with an LLM-as-a-judge.

    Args:
        question: The test question.
        answer: The system's answer.
        reference: The reference answer from the test set.
        hits: The context the system used.
        llm: The client used as judge (ideally a different or stronger model).

    Returns:
        A dictionary with ``faithfulness``, ``correctness`` and ``rationale``.
    """
    user = (
        f"Question: {question}\nContext:\n{format_context(hits, 800)}\n"
        f"Answer: {answer}\nReference answer: {reference}"
    )
    messages = [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": user}]
    result = llm.chat(messages, response_format=JUDGE_SCHEMA, temperature=0.0)
    try:
        verdict = json.loads(result.text)
    except json.JSONDecodeError:
        verdict = None
    if not isinstance(verdict, dict):
        verdict = {"rationale": "the judge returned no valid JSON object"}
    return {
        "faithfulness": _grade(verdict.get("faithfulness")),
        "correctness": _grade(verdict.get("correctness")),
        "rationale": str(verdict.get("rationale", "")),
        "source": result.source,
    }


def _grade(value: Any) -> int:
    """Return a grade from 1 to 5; a missing or unreadable grade counts as 1."""
    try:
        return min(5, max(1, int(value)))
    except (TypeError, ValueError):
        return 1


def citation_accuracy(cited: list[str], relevant: set[str]) -> float:
    """Share of cited documents that are relevant (1.0 if nothing is cited)."""
    if not cited:
        return 1.0
    return sum(1 for c in cited if c in relevant) / len(cited)


def cohen_kappa(a: list[int], b: list[int]) -> float:
    """Agreement of two raters beyond chance (1 = perfect, 0 = chance level).

    Kappa is undefined, and ``nan`` is returned, when both raters give one and
    the same label to every item: the agreement expected by chance is then 1.
    """
    if not a or len(a) != len(b):
        raise ValueError("two equally long, non-empty label lists are required")
    labels = sorted(set(a) | set(b))
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in labels)
    if expected == 1:
        return math.nan
    return (observed - expected) / (1 - expected)
