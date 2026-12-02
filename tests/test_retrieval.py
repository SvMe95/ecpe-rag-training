"""Tests for lexical search, fusion, filters, the per-document limit and query rewriting."""

from dataclasses import replace

import pytest

from pe_rag import llm
from pe_rag.chunking import Chunk
from pe_rag.config import get_settings
from pe_rag.llm import LLMClient
from pe_rag.retrieval import (
    BM25Index,
    infer_filters,
    limit_per_document,
    reciprocal_rank_fusion,
    rewrite_query,
    tokenize,
)
from pe_rag.vectorstore import SearchHit, matches_filters


def chunk(chunk_id: str, text: str) -> Chunk:
    doc_id = chunk_id.split("#")[0]
    return Chunk(chunk_id, doc_id, text, {"doc_id": doc_id})


def hits(*ids: str) -> list[SearchHit]:
    return [SearchHit(chunk(i, i), 1.0, rank, "test") for rank, i in enumerate(ids, start=1)]


def test_tokenize_adds_the_number_of_a_product_code():
    assert {"sh1200", "1200"} <= set(tokenize("SH1200 at 25 °C"))


def test_bm25_prefers_the_chunk_with_the_exact_identifier():
    index = BM25Index(
        [
            chunk("A#0", "The SH1200 module carries 450 A."),
            chunk("B#0", "The SH750 module carries 600 A."),
            chunk("C#0", "General information about power modules."),
        ]
    )
    assert index.search("SH1200 current", k=1)[0].chunk.chunk_id == "A#0"


def test_reciprocal_rank_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([hits("A", "B", "C"), hits("C", "A", "D")])
    assert [h.chunk.chunk_id for h in fused[:2]] == ["A", "C"]


def test_infer_filters_reads_product_and_revision():
    assert infer_filters("What is the Rth of the SH1200?") == {
        "product": "SH1200",
        "current_only": True,
    }
    assert infer_filters("What did Rev B of the sinter specification require?") == {"revision": "B"}
    assert "product" not in infer_filters("Compare the SH750 and the SH1200.")


def test_infer_filters_reads_a_single_document_id():
    assert infer_filters("What was the root cause in the 8D report 8D-302-A?") == {
        "doc_number": "8D-302",
        "revision": "A",
    }
    assert infer_filters("What does PS-101 require?") == {
        "doc_number": "PS-101",
        "current_only": True,
    }
    assert "doc_number" not in infer_filters("What happened to lot L2604-022?")
    assert "doc_number" not in infer_filters("Compare DS-001-B with DS-002-B.")


def test_matches_filters_handles_all_products_and_superseded_revisions():
    general = {"products": ["ALL"], "is_current": True}
    superseded = {"products": ["SH750"], "is_current": False}
    filters = {"product": "SH750", "current_only": True}
    assert matches_filters(general, filters)
    assert not matches_filters(superseded, filters)


def test_limit_per_document_keeps_rank_order():
    kept = limit_per_document(hits("A#0", "A#1", "A#2", "B#0"), max_per_doc=2)
    assert [h.chunk.chunk_id for h in kept] == ["A#0", "A#1", "B#0"]


def test_rewrite_query_returns_three_variants_offline(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An empty cache folder, so that the answer comes from the offline stand-in.
    monkeypatch.setattr(llm, "LLM_CACHE_DIR", tmp_path)
    client = LLMClient(replace(get_settings(), offline=True))
    variants, source = rewrite_query(client, "Which EOL limits apply to the SH1200?")
    assert source == "stub"
    assert len(variants) == 3
    assert variants[0] == "Which EOL limits apply to the SH1200?"
    assert "end-of-line test" in variants[1]
