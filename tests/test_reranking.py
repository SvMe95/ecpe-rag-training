"""Tests for the rerankers: the word comparison and LangChain's listwise reranking."""

import json

import stub_model
from langchain_core.documents import Document

from pe_rag.reranking import LexicalReranker, llm_reranker, rerank, reranker_name

QUESTION = "What is the typical RDS(on) of the SH1200 at 175 °C?"
TEXTS = [
    "Gate charge and switching energies of the SH1200 at 25 °C.",
    "| Drain-source on-resistance | RDS(on) | Tvj = 175 °C |  | 4.6 |  | mΩ |",
    "Mechanical data: weight 310 g, copper baseplate.",
]


def candidates(texts: list[str]) -> list[Document]:
    return [
        Document(text, id=f"DS-002-B#{i}", metadata={"doc_id": "DS-002-B"})
        for i, text in enumerate(texts)
    ]


def test_the_word_comparison_moves_the_table_row_with_the_identifiers_up():
    filler = [f"Note {i} on the packaging of the modules." for i in range(9)]
    texts = [*filler[:5], TEXTS[1], *filler[5:]]
    reordered = rerank(QUESTION, candidates(texts), LexicalReranker())
    assert reordered[0].id == "DS-002-B#5"
    assert len(reordered) == len(texts)
    assert reranker_name(LexicalReranker()).startswith("lexical reranker")


def test_the_course_model_sorts_all_candidates_in_one_request(mock_endpoint):
    before = len(mock_endpoint.requests)
    reordered = rerank(QUESTION, candidates(TEXTS), llm_reranker())
    chats = [r["body"] for r in mock_endpoint.requests[before:] if "messages" in r["body"]]
    assert len(chats) == 1
    assert chats[0]["response_format"]["json_schema"]["name"] == "RankDocuments"
    system = chats[0]["messages"][0]["content"]
    assert system.startswith("Document ID: 0\n```Gate charge")
    assert chats[0]["messages"][1]["content"] == QUESTION
    # The stand-in sorts by the share of question words, like a model that reads them.
    assert [d.id for d in reordered] == ["DS-002-B#1", "DS-002-B#0", "DS-002-B#2"]
    assert reranker_name(llm_reranker()).startswith("LLMListwiseRerank")


class Ranked:
    """Stands in for a reranker that looks up the numbers a model returned, as listwise does."""

    def __init__(self, ids: list[int]) -> None:
        self.ids = ids

    def compress_documents(self, documents, query, callbacks=None):
        return [documents[i] for i in self.ids]


def test_a_number_named_twice_counts_once_and_an_unknown_number_keeps_the_order():
    docs = candidates(TEXTS)

    assert [d.id for d in rerank(QUESTION, docs, Ranked([1, 1, 0]))] == ["DS-002-B#1", "DS-002-B#0"]
    assert [d.id for d in rerank(QUESTION, docs, Ranked([1, 7]))] == [d.id for d in docs]


def test_the_stand_in_ranks_the_documents_of_a_listwise_request_by_question_words():
    context = "".join(f"Document ID: {i}\n```{text}```\n\n" for i, text in enumerate(TEXTS))
    payload = {
        "messages": [
            {"role": "system", "content": context + "Sort the Documents by their relevance."},
            {"role": "user", "content": QUESTION},
        ],
        "response_format": {"type": "json_schema", "json_schema": {"name": "RankDocuments"}},
        "tools": None,
    }
    assert json.loads(stub_model.respond(payload)["text"]) == {"ranked_document_ids": [1, 0, 2]}
