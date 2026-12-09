"""Tests for the embedding model of the settings and its cache."""

from pe_rag import embeddings
from pe_rag.embeddings import get_embeddings
from pe_rag.llm import reset_usage, usage


def _embedding_requests(endpoint) -> list[list[str]]:
    return [r["body"]["input"] for r in endpoint.requests if r["path"].endswith("/embeddings")]


def test_texts_go_to_the_api_as_strings(mock_endpoint, monkeypatch, tmp_path):
    monkeypatch.setattr(embeddings, "INDEX_DIR", tmp_path)
    before = len(_embedding_requests(mock_endpoint))
    vectors = get_embeddings(cached=False).embed_documents(["sinter pressure", "bond wire"])
    assert len(vectors) == 2 and len(vectors[0]) == 1536
    # Strings, not token lists: the same request as without LangChain.
    assert _embedding_requests(mock_endpoint)[before:] == [["sinter pressure", "bond wire"]]


def test_a_second_index_of_the_same_texts_sends_no_request(mock_endpoint, monkeypatch, tmp_path):
    monkeypatch.setattr(embeddings, "INDEX_DIR", tmp_path)
    get_embeddings().embed_documents(["sinter pressure"])
    before = len(_embedding_requests(mock_endpoint))
    vectors = get_embeddings().embed_documents(["sinter pressure", "bond wire"])
    assert _embedding_requests(mock_endpoint)[before:] == [["bond wire"]]
    assert len(vectors) == 2


def test_questions_are_cached_too(mock_endpoint, monkeypatch, tmp_path):
    monkeypatch.setattr(embeddings, "INDEX_DIR", tmp_path)
    get_embeddings().embed_query("What is the sinter pressure?")
    before = len(_embedding_requests(mock_endpoint))
    get_embeddings().embed_query("What is the sinter pressure?")
    assert len(_embedding_requests(mock_endpoint)) == before


def test_embedded_tokens_are_counted_for_the_cost_cell(monkeypatch, tmp_path):
    monkeypatch.setattr(embeddings, "INDEX_DIR", tmp_path)
    reset_usage()
    get_embeddings(cached=False).embed_documents(["sinter pressure of the die attach"])
    assert usage().embedding_requests == 1
    assert usage().embedding_tokens > 0
