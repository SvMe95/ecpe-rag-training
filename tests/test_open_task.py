"""Tests for the check set and the comparison loop of the open task (notebook 06)."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from pe_rag.generation import ABSTAIN, Answer
from pe_rag.open_task import (
    CHECK_TYPES,
    abstained,
    abstention_outcome,
    ask,
    by_type,
    compare,
    evidence_found,
    load_checkset,
    show_answer,
)


def _chunk(doc_id: str) -> Document:
    metadata = {"doc_id": doc_id, "revision": doc_id[-1], "heading": "2 Steps"}
    return Document("text", id=f"{doc_id}#0", metadata=metadata)


def _answer(text: str, *doc_ids: str) -> Answer:
    return Answer("question?", text, list(doc_ids[:1]), [_chunk(d) for d in doc_ids])


def test_the_check_set_has_two_questions_of_each_type() -> None:
    items = load_checkset()
    assert len(items) == 10
    for kind in CHECK_TYPES:
        assert sum(1 for item in items if item["question_type"] == kind) == 2
    for item in items:
        assert bool(item["sources"]) == (item["question_type"] != "no evidence")


def test_the_check_set_asks_no_question_of_the_test_set() -> None:
    from pe_rag.evaluation import load_testset

    asked = {item["question"] for item in load_testset()}
    assert not asked & {item["question"] for item in load_checkset()}


def test_abstained_reads_the_sentence_of_the_system_prompt() -> None:
    assert abstained(ABSTAIN)
    assert abstained("the documents do not contain this information")
    assert not abstained("20 MPa [PS-101-C]")


def test_several_documents_need_all_sources_other_questions_one() -> None:
    several = {"question_type": "several documents", "sources": {"A-001-A", "B-002-A"}}
    single = {"question_type": "value", "sources": {"A-001-A", "B-002-A"}}
    answer = _answer("x", "A-001-A", "C-003-A")
    assert evidence_found(several, answer) is False
    assert evidence_found(single, answer) is True
    assert evidence_found({"question_type": "no evidence", "sources": set()}, answer) is None


@pytest.mark.parametrize(
    ("evidence", "did_abstain", "outcome"),
    [
        (True, False, "right"),
        (True, True, "unneeded"),
        (False, True, "right"),
        (False, False, "missing"),
        (None, True, "right"),
        (None, False, "missing"),
    ],
)
def test_abstention_outcome(evidence: bool | None, did_abstain: bool, outcome: str) -> None:
    assert abstention_outcome(evidence, did_abstain) == outcome


def _row(qid: str, kind: str, correct: bool, evidence: bool | None = True) -> dict[str, Any]:
    return {
        "id": qid,
        "type": kind,
        "evidence": evidence,
        "correct": correct,
        "abstention": "right",
    }


def test_compare_marks_better_and_worse_rows() -> None:
    results = {
        "baseline": [_row("C01", "value", False), _row("C02", "value", True)],
        "variant": [_row("C01", "value", True), _row("C02", "value", False)],
    }
    table = compare(results)
    assert list(table["change"]) == ["better", "worse"]
    assert table.loc["C01", "variant: correct"] == "yes"
    assert table.loc["C02", "baseline: evidence"] == "yes"


def test_by_type_counts_correct_answers_per_type() -> None:
    results = {"baseline": [_row("C01", "value", True), _row("C02", "value", False)]}
    assert by_type(results).loc["value", "baseline"] == "1 of 2"


def test_show_answer_prints_document_revision_and_heading(
    capsys: pytest.CaptureFixture[str],
) -> None:
    show_answer(_answer("20 MPa [WI-201-C]", "WI-201-C"))
    out = capsys.readouterr().out
    assert "WI-201-C" in out and "Rev C" in out and "2 Steps" in out


def test_an_assistant_can_be_a_pipeline_a_chain_or_a_function() -> None:
    class Pipeline:
        def answer(self, question: str) -> Answer:
            return _answer("20 MPa [PS-101-C]", "PS-101-C")

    def with_context(question: str) -> dict[str, Any]:
        return {"answer": "20 MPa [PS-101-C]", "context": [_chunk("PS-101-C")]}

    for assistant in (Pipeline(), RunnableLambda(with_context), with_context):
        answer = ask(assistant, "What is the sinter pressure?")
        assert answer.citations == ["PS-101-C"]
        assert [d.metadata["doc_id"] for d in answer.documents] == ["PS-101-C"]
    text_only = ask(RunnableLambda(lambda q: "20 MPa [PS-101-C]"), "What is the sinter pressure?")
    assert text_only.citations == ["PS-101-C"] and text_only.documents == []
