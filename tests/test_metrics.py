"""Tests for the retrieval metrics and the agreement statistic."""

import math

import pytest

from pe_rag.evaluation import (
    citation_accuracy,
    cohen_kappa,
    hit_rate_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    superseded_first,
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


def test_cohen_kappa():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 0], [0, 1]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_cohen_kappa_is_undefined_when_both_raters_use_one_label():
    assert math.isnan(cohen_kappa([1, 1, 1], [1, 1, 1]))
    assert cohen_kappa([1, 1, 1, 1], [1, 0, 1, 0]) == 0.0
