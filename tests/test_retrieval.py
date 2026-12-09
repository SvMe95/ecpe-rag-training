"""Tests for lexical search, hybrid search, filters, the per-document limit and rewriting."""

import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from pe_rag.llm import get_chat_model
from pe_rag.retrieval import (
    BM25Index,
    BM25Retriever,
    hybrid_retriever,
    infer_filters,
    limit_per_document,
    rewriting_retriever,
    tokenize,
)
from pe_rag.vectorstore import build_vector_store, matches_filters


def chunk(chunk_id: str, text: str, products: tuple[str, ...] = ("ALL",)) -> Document:
    doc_id = chunk_id.split("#")[0]
    metadata = {"doc_id": doc_id, "chunk_id": chunk_id, "products": list(products)}
    metadata["is_current"] = True
    return Document(text, id=chunk_id, metadata=metadata)


CHUNKS = [
    chunk("A#0", "The SH1200 module carries 450 A.", ("SH1200",)),
    chunk("B#0", "The SH750 module carries 600 A.", ("SH750",)),
    chunk("C#0", "General information about power modules."),
]


class Recorder(BaseRetriever):
    """A retriever that notes every query it receives and finds nothing."""

    queries: list[str] = []

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        self.queries.append(query)
        return []


def test_tokenize_adds_the_number_of_a_product_code():
    assert {"sh1200", "1200"} <= set(tokenize("SH1200 at 25 °C"))


def test_bm25_prefers_the_chunk_with_the_exact_identifier():
    index = BM25Index(CHUNKS)
    best, score = index.search("SH1200 current", k=1)[0]
    assert best.id == "A#0" and score > 0
    assert [d.id for d in BM25Retriever(index=index, k=1).invoke("SH1200 current")] == ["A#0"]


def test_bm25_leaves_out_chunks_without_a_query_term():
    assert [d.id for d, _ in BM25Index(CHUNKS).search("SH750", k=5)] == ["B#0"]


def test_hybrid_search_lists_each_chunk_once_and_puts_agreement_first():
    store = build_vector_store(CHUNKS)
    found = hybrid_retriever(store, BM25Index(CHUNKS), k=3).invoke("SH1200 current")
    assert found[0].id == "A#0"
    assert sorted(d.id for d in found) == ["A#0", "B#0", "C#0"]


def test_hybrid_search_applies_the_filters_to_both_methods():
    store = build_vector_store(CHUNKS)
    found = hybrid_retriever(store, BM25Index(CHUNKS), 3, {"product": "SH750"}).invoke("SH1200")
    assert sorted(d.id for d in found) == ["B#0", "C#0"]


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
    docs = [chunk(i, i) for i in ("A#0", "A#1", "A#2", "B#0")]
    assert [d.id for d in limit_per_document(docs, max_per_doc=2)] == ["A#0", "A#1", "B#0"]


@pytest.mark.parametrize(
    ("question", "rewrites"),
    [
        (
            "Which EOL limits apply to the SH1200?",
            [
                "Which end-of-line test limits apply to the SH1200?",
                "end-of-line test limits apply SH1200",
                "end-of-line test limits apply to the SH1200",
            ],
        ),
        (
            "Why so many EOL rejects in L2604-022?",
            [
                "Why so many end-of-line test rejects in L2604-022?",
                "end-of-line test rejects L2604-022",
                "cause of end-of-line test rejects in lot L2604-022",
            ],
        ),
        (
            "Why so many PD fails on the IGBT modules in July?",
            [
                "Why so many partial discharge fails on the IGBT modules in July?",
                "partial discharge fails IGBT modules July",
                "cause of partial discharge fails on the IGBT modules in July",
            ],
        ),
    ],
)
def test_rewriting_searches_with_three_rewrites_and_the_question(question, rewrites):
    # The mock endpoint of conftest.py answers with the rule-based stand-in, whose three
    # rewrites spell out abbreviations, keep the key terms and name the lot.
    recorder = Recorder(queries=[])
    rewriting_retriever(recorder, get_chat_model()).invoke(question)
    assert recorder.queries == [*rewrites, question]
