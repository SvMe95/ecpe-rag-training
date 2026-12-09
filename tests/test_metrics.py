"""Tests for the retrieval metrics and the agreement statistic."""

import math
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException

from pe_rag.evaluation import (
    JUDGE_VERDICT,
    citation_accuracy,
    cohen_kappa,
    count_values_in_context,
    evaluate_retrieval,
    hit_rate_at_k,
    judge_answer,
    load_judge_items,
    mean,
    ndcg_at_k,
    read_results,
    recall_at_k,
    reciprocal_rank,
    reference_value,
    superseded_first,
    value_in_context,
    value_in_row,
    write_results,
)


def test_recall_and_hit_rate():
    assert recall_at_k(["A", "B", "C"], {"A", "D"}, 2) == 0.5
    assert hit_rate_at_k(["B", "A"], {"A"}, 1) == 0.0
    assert hit_rate_at_k(["B", "A"], {"A"}, 2) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank(["B", "A"], {"A"}) == 0.5
    assert reciprocal_rank(["B", "C"], {"A"}) == 0.0


def test_ndcg_rewards_good_order():
    assert ndcg_at_k(["A", "B"], {"A"}, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["B", "A"], {"A"}, 2) == pytest.approx(1 / math.log2(3))


def test_superseded_first_detects_an_old_revision_on_top():
    assert superseded_first(["PS-101-B", "PS-101-C"], {"PS-101-C"}) == 1.0
    assert superseded_first(["PS-101-C", "PS-101-B"], {"PS-101-C"}) == 0.0


def test_citation_accuracy():
    assert citation_accuracy(["A", "X"], {"A"}) == 0.5
    assert citation_accuracy([], {"A"}) is None


def test_judge_items_carry_their_passage_as_one_chunk():
    items = load_judge_items()
    assert len(items) == 12
    for item in items:
        (chunk,) = item["documents"]
        assert chunk.page_content == item["context"]
        assert item["context"].startswith(f"[{chunk.metadata['doc_id']}]")
    assert items[0]["documents"][0].metadata["doc_id"] == "PS-101-C"


def test_cohen_kappa():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 0], [0, 1]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_cohen_kappa_is_undefined_when_both_raters_use_one_label():
    assert math.isnan(cohen_kappa([1, 1, 1], [1, 1, 1]))
    assert cohen_kappa([1, 1, 1, 1], [1, 0, 1, 0]) == 0.0


class _JudgeModel:
    """Stands in for a chat model whose structured output returns one fixed verdict."""

    def __init__(self, verdict: object) -> None:
        self.verdict = verdict

    def with_structured_output(self, schema: dict, **options: object) -> "_JudgeModel":
        return self

    def invoke(self, messages: list) -> object:
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict


def test_the_judge_schema_lists_the_grades_instead_of_a_range():
    grade = JUDGE_VERDICT["properties"]["faithfulness"]
    assert grade == {"type": "integer", "enum": [1, 2, 3, 4, 5]}
    assert JUDGE_VERDICT["properties"]["correctness"] == grade


def test_judge_grades_are_whole_numbers_from_1_to_5_whatever_the_model_returns():
    model = _JudgeModel({"faithfulness": "4", "correctness": 9, "rationale": "supported"})
    verdict = judge_answer("question", "answer", "reference", [], model)
    assert (verdict["faithfulness"], verdict["correctness"]) == (4, 5)
    assert verdict["rationale"] == "supported"


def test_a_verdict_that_is_no_json_object_counts_as_the_lowest_grade():
    for answer in (OutputParserException("The answer is faithful."), [5, 5]):
        verdict = judge_answer("question", "answer", "reference", [], _JudgeModel(answer))
        assert (verdict["faithfulness"], verdict["correctness"]) == (1, 1)
        assert "no valid JSON" in verdict["rationale"]


def test_results_file_keeps_the_numbers_and_how_they_were_measured(tmp_path):
    summary = {
        "baseline": {"recall_at_5": 0.9, "mrr": 0.748},
        "improved": {"recall_at_5": 0.975, "mrr": 0.91},
    }

    from pe_rag.reranking import LexicalReranker

    def pipeline(rerank: bool) -> SimpleNamespace:
        # Only the part of a pipeline that write_results reads.
        return SimpleNamespace(reranker=LexicalReranker() if rerank else None)

    path = tmp_path / "results.csv"
    write_results(path, summary, {"baseline": pipeline(False), "improved": pipeline(True)})
    # A comment line above the table, as a participant might add one, is skipped.
    path.write_text("# my own run\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    metrics, runs = read_results(path)
    assert metrics == summary
    assert runs["baseline"] == {
        "embedding_backend": "mock-embedding (API)",
        "reranker": "none",
        "produced_by": "04_evaluation",
    }
    assert runs["improved"]["reranker"].startswith("lexical reranker")


def test_reference_value_reads_the_first_number_and_its_unit_of_a_value_question():
    row = {"question_type": "factual_table", "reference_answer": "1.95 mΩ maximum at 25 °C."}
    assert reference_value(row) == ("1.95", "mΩ")
    procedural = {"question_type": "procedural", "reference_answer": "Every 24 h."}
    assert reference_value(procedural) is None


def test_a_value_counts_only_in_a_row_that_names_its_unit():
    row = "| Short-circuit withstand time | tSC | VDD = 800 V | 2.0 |  |  | µs |"
    assert value_in_row("2.0", "µs", row)
    # The naive parser writes every cell on a line of its own: the column is lost.
    assert not value_in_row("2.0", "µs", "Short-circuit withstand time\n2.0\nµs")
    # A unit in the header row of the table counts for the rows below it.
    table = "| Test | B10 [cycles] |\n|---|---|\n| Power cycling | 205,000 |"
    assert value_in_row("205,000", "cycles", table)
    # 20 is not part of 120, and a number without a unit only needs to be there.
    assert not value_in_row("20", "MPa", "| Pressure | 120 MPa |")
    assert value_in_row("0.80", None, "a ratio of 0.80")


def test_value_in_context_reads_only_relevant_documents_and_skips_other_questions():
    def hit(doc_id: str, text: str) -> Document:
        return Document(text, id=f"{doc_id}#0", metadata={"doc_id": doc_id})

    item = {
        "question_type": "factual_table",
        "reference_answer": "2.0 µs.",
        "sources": {"DS-002-B"},
    }
    assert value_in_context([hit("DS-002-B", "| tSC | 2.0 | µs |")], item) == 1.0
    assert value_in_context([hit("DS-001-B", "| tSC | 2.0 | µs |")], item) == 0.0
    other = {"question_type": "multi_doc", "reference_answer": "2.0 µs.", "sources": {"A"}}
    assert value_in_context([hit("A", "| tSC | 2.0 | µs |")], other) is None
    rows = [{"value_in_context": 1.0}, {"value_in_context": None}, {"value_in_context": 0.0}]
    assert mean(rows, "value_in_context") == 0.5


def test_values_in_context_are_counted_over_the_value_questions():
    rows = [{"value_in_context": 1.0}, {"value_in_context": 0.0}, {"value_in_context": None}]
    assert count_values_in_context(rows) == (1, 2)


def test_evaluate_retrieval_gives_the_same_rows_with_several_workers():
    def search(question: str) -> list[Document]:
        doc_id = question.split()[-1]
        text = f"| Value | {len(question)} | V |"
        return [Document(text, id=f"{doc_id}#0", metadata={"doc_id": doc_id})]

    testset = []
    for i in range(12):
        question = f"question {'x' * i} D{i % 3}"
        testset.append(
            {
                "id": f"Q{i:02}",
                "question": question,
                "sources": set() if i == 5 else {f"D{i % 2}"},
                "question_type": "factual_table",
                "reference_answer": f"{len(question) + i % 2} V.",
            }
        )
    one = evaluate_retrieval(search, testset, k=5)
    eight = evaluate_retrieval(search, testset, k=5, workers=8)
    assert one == eight
    assert [row["id"] for row in one] == [f"Q{i:02}" for i in range(12) if i != 5]
