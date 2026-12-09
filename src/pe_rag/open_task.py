"""The check set and the comparison loop of the open task in notebook 06 (decision 190).

The participants change one part of the pipeline and compare their variant with the improved
pipeline of the course on ten new questions. An assistant here is an object with a method
``answer(question)`` that returns an ``Answer``, like ``RagPipeline``, or a LangChain chain or
function that takes the question. A chain may return an ``Answer``, a dictionary with the
answer text under ``answer`` and the chunks under ``context``, or the answer text alone, which
leaves the check without chunks.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from pe_rag.evaluation import judge_answer, load_csv
from pe_rag.generation import ABSTAIN, Answer, extract_citations

# The kinds of question in the check set, in the order of the table.
CHECK_TYPES = ("value", "valid revision", "work instruction", "several documents", "no evidence")
# A judge grade from this value up counts as a correct and complete answer.
CORRECT_FROM = 4


Assistant = Any  # an object with answer(question), a LangChain chain or a function


def ask(assistant: Assistant, question: str) -> Answer:
    """Ask an assistant one question and return its answer with the chunks it used."""
    if hasattr(assistant, "answer"):
        result = assistant.answer(question)
    elif isinstance(assistant, Runnable):
        result = assistant.invoke(question)
    elif callable(assistant):
        result = assistant(question)
    else:
        raise TypeError(f"cannot ask {type(assistant).__name__}: no answer(), invoke() or call")
    if isinstance(result, Answer):
        return result
    if isinstance(result, dict):
        text = str(result.get("answer", ""))
        return Answer(question, text, extract_citations(text), list(result.get("context", [])))
    text = getattr(result, "text", result)
    return Answer(question, str(text), extract_citations(str(text)), [])


def load_checkset() -> list[dict[str, Any]]:
    """Load the ten questions of the check set. ``sources`` becomes a set of document IDs."""
    rows: list[dict[str, Any]] = list(load_csv("checkset.csv"))
    for row in rows:
        row["sources"] = {s.strip() for s in row["source_doc_ids"].split(";") if s.strip()}
    return rows


def show_answer(answer: Answer, width: int = 70) -> None:
    """Print the question, the answer, the cited documents and the chunks behind it.

    Each chunk shows its document, revision and section heading (– when it has none).
    """
    print("Question:", answer.question)
    print("Answer:  ", answer.text)
    print("Cited:   ", ", ".join(answer.citations) or "nothing")
    print("Chunks:")
    for doc in answer.documents:
        m = doc.metadata
        where = m.get("heading") or "–"
        print(f"    {m.get('doc_id', ''):10} Rev {m.get('revision', ''):2} {where[:width]}")
    print()


def abstained(text: str) -> bool:
    """Whether an answer says that the documents do not contain the information."""
    return ABSTAIN.rstrip(".").lower() in text.lower()


def evidence_found(item: dict[str, Any], answer: Answer) -> bool | None:
    """Whether the chunks hold the documents that the answer needs.

    A question about several documents needs all of them, any other question one of them.
    A question without evidence has none to find and gives None.
    """
    if not item["sources"]:
        return None
    found = {doc.metadata.get("doc_id") for doc in answer.documents}
    if item["question_type"] == "several documents":
        return item["sources"] <= found
    return bool(item["sources"] & found)


def abstention_outcome(evidence: bool | None, did_abstain: bool) -> str:
    """Whether the assistant abstained exactly when the evidence was missing.

    Returns:
        "right" if it abstained without evidence or answered with evidence, "missing" if it
        answered without evidence, "unneeded" if it abstained although the evidence was there.
    """
    if evidence:
        return "unneeded" if did_abstain else "right"
    return "right" if did_abstain else "missing"


def check_assistant(
    assistant: Assistant, items: list[dict[str, Any]], judge: BaseChatModel | None = None
) -> list[dict[str, Any]]:
    """Let an assistant answer every question and grade the three points of the open task.

    A judge (step W4.5) grades whether an answer is correct and complete against the reference
    answer. For a question without evidence the correct answer is the abstention, which needs
    no judge.

    Args:
        assistant: The pipeline or variant to check.
        items: Questions of the check set.
        judge: The chat model used as judge. ``get_chat_model()`` if omitted.

    Returns:
        One row per question with the answer, the three points and the judge's rationale.
    """
    rows = []
    for item in items:
        answer = ask(assistant, item["question"])
        evidence = evidence_found(item, answer)
        did_abstain = abstained(answer.text)
        if item["sources"]:
            verdict = judge_answer(
                item["question"], answer.text, item["reference_answer"], answer.documents, judge
            )
            correct = verdict["correctness"] >= CORRECT_FROM
            rationale = verdict["rationale"]
        else:
            correct = did_abstain
            rationale = "abstained" if did_abstain else "answered without evidence"
        rows.append(
            {
                "id": item["id"],
                "type": item["question_type"],
                "answer": answer,
                "evidence": evidence,
                "correct": correct,
                "abstention": abstention_outcome(evidence, did_abstain),
                "rationale": rationale,
            }
        )
    return rows


def _mark(value: bool | None) -> str:
    return "–" if value is None else ("yes" if value else "no")


def _points(row: dict[str, Any]) -> int:
    """Good marks of one answer: evidence found or not needed, correct, right abstention."""
    return (row["evidence"] is not False) + row["correct"] + (row["abstention"] == "right")


def compare(results: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    """Put the checks of two or more assistants side by side, one row per question.

    The column "change" compares the last assistant with the first: "better" when it has more
    good marks on a question, "worse" when it has fewer.

    Args:
        results: The rows of ``check_assistant`` per name, the reference first.

    Returns:
        The comparison table.
    """
    names = list(results)
    first, last = results[names[0]], results[names[-1]]
    table = pd.DataFrame(
        {"id": [row["id"] for row in first], "type": [row["type"] for row in first]}
    )
    for name in names:
        rows = results[name]
        table[f"{name}: evidence"] = [_mark(row["evidence"]) for row in rows]
        table[f"{name}: correct"] = [_mark(row["correct"]) for row in rows]
        table[f"{name}: abstention"] = [row["abstention"] for row in rows]
    if len(names) > 1:
        change = []
        for a, b in zip(first, last, strict=True):
            diff = _points(b) - _points(a)
            change.append("better" if diff > 0 else "worse" if diff < 0 else "same")
        table["change"] = change
    return table.set_index("id")


def by_type(results: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    """Count the correct answers of each assistant per kind of question."""
    counts = {}
    for name, rows in results.items():
        counts[name] = [
            f"{sum(r['correct'] for r in rows if r['type'] == kind)} of "
            f"{sum(1 for r in rows if r['type'] == kind)}"
            for kind in CHECK_TYPES
        ]
    return pd.DataFrame(counts, index=pd.Index(CHECK_TYPES, name="type"))
