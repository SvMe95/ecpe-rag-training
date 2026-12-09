"""Evaluation: test set, retrieval metrics, LLM-as-a-judge and judge validation."""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel

from pe_rag.config import EVAL_DIR, get_settings
from pe_rag.generation import format_context
from pe_rag.llm import get_chat_model
from pe_rag.reranking import reranker_name


def load_csv(name: str) -> list[dict[str, str]]:
    """Read a CSV file from ``data/eval`` and skip comment lines."""
    with (EVAL_DIR / name).open(encoding="utf-8", newline="") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    return list(csv.DictReader(lines))


def load_testset() -> list[dict[str, Any]]:
    """Load the test set. ``sources`` becomes a set of document IDs."""
    rows = load_csv("testset.csv")
    for row in rows:
        row["sources"] = {s.strip() for s in row["source_doc_ids"].split(";") if s.strip()}
    return rows


def ranked_doc_ids(docs: list[Document]) -> list[str]:
    """Document IDs in rank order, each listed once (several chunks, one doc)."""
    return list(dict.fromkeys(d.metadata["doc_id"] for d in docs))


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


# Question types whose reference answer starts with one value from a table or a list. These
# are the value questions of the theory module on chunking, 26 of the 40 answerable ones.
VALUE_TYPES = ("factual_table", "variant_disambiguation", "revision_sensitive")
# The first number of a reference answer and the unit that follows it, if any.
_VALUE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([A-Za-z%°µΩ][\w/°µΩ]*)?")
# The rule below the header row of a Markdown table, such as |---|---|.
_TABLE_RULE = re.compile(r"^\|\s*:?-{3,}")


def reference_value(item: dict[str, Any]) -> tuple[str, str | None] | None:
    """The value that a value question asks for, the first number of its reference answer.

    Args:
        item: A row of the test set.

    Returns:
        The number as written in the reference answer and the unit after it (None if it has
        none), or None for a question of another type, which asks for no single value.
    """
    if item.get("question_type") not in VALUE_TYPES:
        return None
    found = _VALUE.search(item.get("reference_answer", ""))
    return (found.group(1), found.group(2)) if found else None


def value_in_row(value: str, unit: str | None, text: str) -> bool:
    """Whether ``text`` holds ``value`` as a number of its own, in a row that names its unit.

    The unit has to stand on the same line as the number, or in the header row of the table
    that the number belongs to, as in "| B10 [cycles] |" above "| 205,000 |". A number on a line
    of its own with the unit somewhere else does not count, because a reader can no longer tell
    which column it belongs to, for example whether 4.6 is the typical or the maximum value.

    Args:
        value: The number as written in the reference answer, such as "2.0".
        unit: Its unit, such as "µs", or None for a number without a unit.
        text: The text of one chunk.

    Returns:
        True if the number stands in a row together with its unit.
    """
    # 20 must not match 120, 20.5 or 2,000: no digit, point or comma directly around it.
    number = re.compile(rf"(?<![\d.,]){re.escape(value)}(?![\d]|[.,]\d)")
    # The unit stands after a space, a cell border or a bracket, as in "2.0 µs" or "| µs |".
    unit_mark = re.compile(rf"(?:^|[\s|(\[]){re.escape(unit)}(?![\w])") if unit else None

    def names_unit(line: str) -> bool:
        return unit_mark is None or bool(unit_mark.search(line))

    lines = text.splitlines()
    header = ""
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("|"):
            header = ""  # a line outside a table ends the table
        elif i + 1 < len(lines) and _TABLE_RULE.match(lines[i + 1].strip()):
            header = line  # the row above the rule names the columns
        if number.search(line) and (names_unit(line) or names_unit(header)):
            return True
    return False


def value_in_context(docs: list[Document], item: dict[str, Any]) -> float | None:
    """1.0 if a hit from a relevant document holds the reference value in its row, else 0.0.

    MRR and recall count documents. This measure reads the text of the chunks that reach the
    model and asks whether the value of the reference answer is among them, with its unit. It
    counts only chunks of the relevant documents, so a matching number in another document
    does not count.

    Args:
        docs: The chunks that reach the model, best first.
        item: A row of the test set.

    Returns:
        1.0 or 0.0 for a value question, None for a question that asks for no single value.
        ``mean`` leaves None out of the average.
    """
    expected = reference_value(item)
    if expected is None:
        return None
    value, unit = expected
    relevant = [doc for doc in docs if doc.metadata["doc_id"] in item["sources"]]
    return float(any(value_in_row(value, unit, doc.page_content) for doc in relevant))


def evaluate_retrieval(
    search: Callable[[str], list[Document]],
    testset: list[dict[str, Any]],
    k: int = 5,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Run every answerable test question through ``search`` and score it.

    Args:
        search: Function that takes a question and returns the ranked chunks.
        testset: Rows from ``load_testset``.
        k: Cut-off for hit rate, recall, nDCG and the value check.
        workers: Questions searched at the same time. More than one saves time when each
            search waits for a model, as with ``llm_reranker()``. The rows keep the order of the
            test set either way.

    Returns:
        One dictionary of metrics per question.
    """
    # Unanswerable questions have no relevant documents.
    items = [item for item in testset if item["sources"]]
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda item: search(item["question"]), items))
    else:
        results = [search(item["question"]) for item in items]
    rows = []
    for item, docs in zip(items, results, strict=True):
        retrieved = ranked_doc_ids(docs)
        rows.append(
            {
                "id": item["id"],
                "question_type": item.get("question_type", ""),
                "hit_rate": hit_rate_at_k(retrieved, item["sources"], k),
                "recall": recall_at_k(retrieved, item["sources"], k),
                "mrr": reciprocal_rank(retrieved, item["sources"]),
                "ndcg": ndcg_at_k(retrieved, item["sources"], k),
                "superseded_first": superseded_first(retrieved[:k], item["sources"]),
                "value_in_context": value_in_context(docs[:k], item),
                "retrieved": ";".join(retrieved[:k]),
            }
        )
    return rows


def mean(rows: list[dict[str, Any]], key: str) -> float:
    """Average of one metric over the rows that have it.

    A row without the metric, such as a question that asks for no single value in the column
    ``value_in_context``, stays out of the average.
    """
    values = [r[key] for r in rows if r.get(key) is not None]
    return sum(values) / max(1, len(values))


def summarise_retrieval(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Average each retrieval metric over the answerable questions (steps W4.2 and W4.4).

    Args:
        rows: The rows of ``evaluate_retrieval``.

    Returns:
        The mean of each metric, under the names of ``qa/eval_results.csv``.
    """
    return {
        "recall_at_5": mean(rows, "recall"),
        "hit_rate_at_5": mean(rows, "hit_rate"),
        "mrr": mean(rows, "mrr"),
        "ndcg_at_5": mean(rows, "ndcg"),
        "superseded_first": mean(rows, "superseded_first"),
        "value_in_context": mean(rows, "value_in_context"),
    }


def count_values_in_context(rows: list[dict[str, Any]]) -> tuple[int, int]:
    """How many value questions have their value in the context, and how many there are.

    Args:
        rows: The rows of ``evaluate_retrieval``.

    Returns:
        The questions whose value reaches the model, and all questions that ask for one value.
    """
    values = [row["value_in_context"] for row in rows if row.get("value_in_context") is not None]
    return int(sum(values)), len(values)


# The columns that say how a run was produced. A number in a results file can only be
# compared with another number when both were measured in the same way (step W4.6).
RUN_COLUMNS = ["embedding_backend", "reranker", "produced_by"]


def write_results(
    path: Path, summary: dict[str, dict[str, float]], pipelines: dict[str, Any]
) -> None:
    """Save the average metrics of each configuration with how the run was produced.

    Args:
        path: The CSV file to write, such as ``qa/eval_results.csv``.
        summary: The average metrics of each configuration, by configuration name.
        pipelines: The pipeline of each configuration. Its embedding model and its reranker
            are written next to the numbers.
    """
    metric_names = list(next(iter(summary.values())))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["config", *metric_names, *RUN_COLUMNS])
        writer.writeheader()
        for name, metrics in summary.items():
            pipeline = pipelines[name]
            writer.writerow(
                {
                    "config": name,
                    **{key: f"{value:.3f}" for key, value in metrics.items()},
                    "embedding_backend": f"{get_settings().embedding_model} (API)",
                    "reranker": reranker_name(pipeline.reranker),
                    "produced_by": "04_evaluation",
                }
            )


def read_results(path: Path) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, str]]]:
    """Read a results file written by ``write_results``.

    Args:
        path: The CSV file, such as ``qa/eval_results.csv``.

    Returns:
        The metrics of each configuration as numbers, and for each configuration the
        columns that say how its run was produced.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
    metrics = {
        row["config"]: {
            key: float(value) for key, value in row.items() if key not in ["config", *RUN_COLUMNS]
        }
        for row in rows
    }
    runs = {row["config"]: {key: row[key] for key in RUN_COLUMNS} for row in rows}
    return metrics, runs


# The charts of the notebooks look like the charts of day 1 of the ECPE course (decision 172).
# ``pe_rag.charts`` draws them with this style.
CHART_STYLE = {
    "font.size": 11,
    "axes.edgecolor": "#97A1B0",
    "axes.labelcolor": "#333333",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "legend.frameon": False,
}


def ablation_order(ablation: dict[str, dict[str, float]]) -> list[str]:
    """Return the variants of an ablation, the one that loses most first (step W4.4).

    The order follows what an answer fails on: fewest reference values in the context first,
    then the most questions with another revision above the right one, then the lowest MRR.

    Args:
        ablation: The averaged metrics of each variant, with the keys ``"value_in_context"``,
            ``"superseded_first"`` and ``"mrr"``.

    Returns:
        The names of the variants in that order.
    """

    def loss(name: str) -> tuple[float, float, float]:
        metrics = ablation[name]
        return (metrics["value_in_context"], -metrics["superseded_first"], metrics["mrr"])

    return sorted(ablation, key=loss)


def german_number(value: float, digits: int = 2) -> str:
    """Return a number with a decimal comma, as the German texts write it: 0.734 -> 0,73."""
    return f"{value:.{digits}f}".replace(".", ",")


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
# The title names the schema in the request, for with_structured_output.
JUDGE_SCHEMA = {"title": "judge_verdict", **JUDGE_VERDICT}

JUDGE_PROMPT = """You grade answers of an engineering assistant.
faithfulness: 5 = every statement is supported by the context, 1 = mostly unsupported.
correctness: 5 = matches the reference answer, 1 = contradicts or misses it.
An answer that correctly says the documents do not contain the information is
correct when the reference answer says so too."""


def judge_answer(
    question: str,
    answer: str,
    reference: str,
    docs: list[Document],
    model: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Grade one answer with an LLM-as-a-judge.

    Args:
        question: The test question.
        answer: The system's answer.
        reference: The reference answer from the test set.
        docs: The context the system used.
        model: The chat model used as judge (ideally a different or stronger model).
            ``get_chat_model()`` if omitted.

    Returns:
        A dictionary with ``faithfulness``, ``correctness`` and ``rationale``.
    """
    user = (
        f"Question: {question}\nContext:\n{format_context(docs, 800)}\n"
        f"Answer: {answer}\nReference answer: {reference}"
    )
    judge = (model or get_chat_model()).with_structured_output(
        JUDGE_SCHEMA, method="json_schema", strict=True
    )
    try:
        verdict = judge.invoke([("system", JUDGE_PROMPT), ("human", user)])
    except OutputParserException:  # an answer that is no JSON object of the schema
        verdict = None
    if not isinstance(verdict, dict):
        verdict = {"rationale": "the judge returned no valid JSON object"}
    return {
        "faithfulness": _grade(verdict.get("faithfulness")),
        "correctness": _grade(verdict.get("correctness")),
        "rationale": str(verdict.get("rationale", "")),
    }


def load_judge_items(name: str = "judge_validation.csv") -> list[dict[str, Any]]:
    """Load the example answers with reference grades, each with its passage as a document.

    Every row holds a question, an example answer, the reference answer, the passage the
    answer was written from and the reference grades. ``judge_answer`` reads the context as
    LangChain documents, so the passage becomes one document. Its document ID is the ID in
    square brackets at the start of the passage.

    Args:
        name: File name in ``data/eval``.

    Returns:
        The rows as dictionaries, each with the extra key ``documents``.
    """
    items: list[dict[str, Any]] = list(load_csv(name))
    for item in items:
        passage = item["context"]
        doc_id = passage[1 : passage.index("]")] if passage.startswith("[") else "context"
        metadata = {"doc_id": doc_id, "title": doc_id}
        item["documents"] = [Document(page_content=passage, metadata=metadata)]
    return items


def _grade(value: Any) -> int:
    """Return a grade from 1 to 5. A missing or unreadable grade counts as 1."""
    try:
        return min(5, max(1, int(value)))
    except (TypeError, ValueError):
        return 1


def citation_accuracy(cited: list[str], relevant: set[str]) -> float | None:
    """Share of cited documents that are relevant.

    An answer without citations, such as the abstention sentence, has no share
    to measure: the function returns ``None`` ("no citations") instead of a
    score, so that it neither raises nor lowers an average.
    """
    if not cited:
        return None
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


def value_in_answer(value: str, text: str) -> bool:
    """Whether an answer states the number of a reference value (step W4.3).

    Answers write numbers more freely than tables: "4,000 cN" for 4000 cN, "5%" for 5 % or
    "60 minutes" for 60 min. The check therefore compares only the number, with the commas
    between thousands removed on both sides, and leaves out the unit.

    Args:
        value: The number as written in the reference answer, such as "4000" or "205,000".
        text: The generated answer.

    Returns:
        True if the answer contains the number as a number of its own.
    """
    number = value.replace(",", "")
    plain = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return bool(re.search(rf"(?<![\d.]){re.escape(number)}(?![\d]|\.\d)", plain))


# The four outcomes of a value question in step W4.3, by value in context and value in answer.
# The check compares only the number, so "number named" does not prove a correct answer.
ERROR_KINDS = {
    (True, True): "number named",
    (True, False): "generation error",
    (False, False): "retrieval error",
    (False, True): "number named without the value row",
}


def split_errors(items: list[dict[str, Any]], answers: list[Any], k: int = 5) -> dict[str, list]:
    """Sort the answers to value questions by whether they name the reference number.

    A retrieval error leaves the value out of the context, so the model cannot answer. A
    generation error has the value in the context, and the answer still misses it. An answer
    can also name the number although no context row holds the value with its unit, for
    example when the number stood on a line of its own or the model knew it. Only the number
    is compared, so an answer that names it in a wrong context still counts as named.

    Args:
        items: Value questions of the test set.
        answers: The answer of the pipeline to each question, with the chunks it used.
        k: Number of chunks that reached the model.

    Returns:
        The question IDs of each kind of ``ERROR_KINDS``.
    """
    kinds: dict[str, list] = {kind: [] for kind in ERROR_KINDS.values()}
    for item, answer in zip(items, answers, strict=True):
        expected = reference_value(item)
        if expected is None:
            continue
        in_context = bool(value_in_context(answer.documents[:k], item))
        in_answer = value_in_answer(expected[0], answer.text)
        kinds[ERROR_KINDS[(in_context, in_answer)]].append(item["id"])
    return kinds
