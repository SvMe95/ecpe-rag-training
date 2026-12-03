"""Tests for the retrieval metrics and the agreement statistic."""

import math
from types import SimpleNamespace

import pytest

from pe_rag.evaluation import (
    JUDGE_VERDICT,
    citation_accuracy,
    cohen_kappa,
    hit_rate_at_k,
    judge_answer,
    load_judge_items,
    ndcg_at_k,
    read_results,
    recall_at_k,
    reciprocal_rank,
    superseded_first,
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
    assert citation_accuracy([], {"A"}) == 1.0


def test_judge_items_carry_their_passage_as_one_search_hit():
    items = load_judge_items()
    assert len(items) == 12
    for item in items:
        (hit,) = item["hits"]
        assert hit.chunk.text == item["context"]
        assert item["context"].startswith(f"[{hit.doc_id}]")
    assert items[0]["hits"][0].doc_id == "PS-101-C"


def test_cohen_kappa():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 0], [0, 1]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_cohen_kappa_is_undefined_when_both_raters_use_one_label():
    assert math.isnan(cohen_kappa([1, 1, 1], [1, 1, 1]))
    assert cohen_kappa([1, 1, 1, 1], [1, 0, 1, 0]) == 0.0


class _JudgeModel:
    """Stands in for the client: it returns one fixed text as the verdict."""

    def __init__(self, text: str) -> None:
        self.text = text

    def chat(self, messages: list, **options: object) -> SimpleNamespace:
        return SimpleNamespace(text=self.text, source="live")


def test_the_judge_schema_lists_the_grades_instead_of_a_range():
    grade = JUDGE_VERDICT["properties"]["faithfulness"]
    assert grade == {"type": "integer", "enum": [1, 2, 3, 4, 5]}
    assert JUDGE_VERDICT["properties"]["correctness"] == grade


def test_judge_grades_are_whole_numbers_from_1_to_5_whatever_the_model_returns():
    model = _JudgeModel('{"faithfulness": "4", "correctness": 9, "rationale": "supported"}')
    verdict = judge_answer("question", "answer", "reference", [], model)
    assert (verdict["faithfulness"], verdict["correctness"]) == (4, 5)
    assert verdict["rationale"] == "supported"
    assert verdict["source"] == "live"


def test_a_verdict_that_is_no_json_object_counts_as_the_lowest_grade():
    for text in ("The answer is faithful.", "[5, 5]"):
        verdict = judge_answer("question", "answer", "reference", [], _JudgeModel(text))
        assert (verdict["faithfulness"], verdict["correctness"]) == (1, 1)
        assert "no valid JSON" in verdict["rationale"]


def test_results_file_keeps_the_numbers_and_how_they_were_measured(tmp_path):
    summary = {
        "baseline": {"recall_at_5": 0.9, "mrr": 0.748},
        "improved": {"recall_at_5": 0.975, "mrr": 0.91},
    }

    def pipeline(rerank: bool) -> SimpleNamespace:
        # Only the parts of a pipeline that write_results reads.
        return SimpleNamespace(
            embedder=SimpleNamespace(name="local model"),
            reranker=SimpleNamespace(name="lexical reranker"),
            config=SimpleNamespace(rerank=rerank),
        )

    path = tmp_path / "results.csv"
    write_results(path, summary, {"baseline": pipeline(False), "improved": pipeline(True)}, True)
    # A comment line above the table, as a participant might add one, is skipped.
    path.write_text("# my own run\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    metrics, runs = read_results(path)
    assert metrics == summary
    assert runs["baseline"] == {
        "offline": "1",
        "embedding_backend": "local model",
        "reranker": "none",
        "produced_by": "04_evaluation",
    }
    assert runs["improved"]["reranker"] == "lexical reranker"
