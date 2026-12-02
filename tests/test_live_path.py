"""The live path from the first to the last request, against a mock endpoint.

No test here needs network access: ``mock_endpoint`` answers on this computer over real
HTTP, as strictly as a reasoning model in the cloud. The tests cover what the offline
mode cannot: the request format, embeddings through the API, the adaptations of the
client and the error messages.
"""

import pytest
from mock_endpoint import PROFILES, MockEndpoint, Rules

from pe_rag import embeddings, llm
from pe_rag.agent import Agent
from pe_rag.config import get_settings
from pe_rag.embeddings import get_embedder
from pe_rag.evaluation import judge_answer
from pe_rag.ingestion import Document
from pe_rag.llm import LLMClient, explain_error
from pe_rag.pipeline import IMPROVED, RagPipeline

QUESTION = [{"role": "user", "content": "Name one task of a power module."}]


@pytest.fixture
def live(monkeypatch, tmp_path):
    """Return a function that starts a mock endpoint and points the settings at it."""
    started = []

    def start(rules: Rules = PROFILES["strict"], effort: str = "none") -> MockEndpoint:
        endpoint = MockEndpoint(rules).start()
        started.append(endpoint)
        monkeypatch.setenv("TRAINING_OFFLINE", "0")
        monkeypatch.setenv("LLM_BASE_URL", endpoint.base_url)
        monkeypatch.setenv("LLM_API_KEY", "test-key")
        monkeypatch.setenv("LLM_MODEL", "mock-chat")
        monkeypatch.setenv("EMBEDDING_MODEL", "mock-embedding")
        monkeypatch.setenv("LLM_REASONING_EFFORT", effort)
        return endpoint

    monkeypatch.setattr(embeddings, "INDEX_DIR", tmp_path)  # keep the real cache clean
    monkeypatch.setattr(llm, "_ADAPTED", {})
    monkeypatch.setattr(llm, "_NOTICES", set())
    llm.reset_usage()
    yield start
    for endpoint in started:
        endpoint.stop()


def test_a_chat_request_travels_over_http_and_is_counted(live):
    endpoint = live()
    reply = LLMClient().chat(QUESTION)
    assert reply.source == "live"
    assert reply.text and "[OFFLINE STUB]" not in reply.text
    assert reply.model == "mock-chat-2026-11-30"
    body = endpoint.requests[0]["body"]
    assert endpoint.requests[0]["key_sent"]
    assert body["reasoning_effort"] == "none"
    assert body["temperature"] == 0.0
    assert "max_completion_tokens" in body
    assert llm.usage().chat_requests == 1
    assert llm.adaptations() == []


def test_embeddings_come_from_the_api_and_are_cached(live):
    endpoint = live()
    embedder = get_embedder()
    assert embedder.name == "mock-embedding (API)"
    texts = ["The sinter pressure is 20 MPa.", "Sintering uses a pressure of 20 MPa.", "Lunch."]
    vectors = embedder.embed(texts)
    assert vectors.shape == (3, 1536)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]
    sent = len(endpoint.requests)
    assert (get_embedder().embed(texts) == vectors).all()  # a new embedder reads the cache
    assert len(endpoint.requests) == sent
    assert llm.usage().embedding_requests == 1
    assert llm.usage().embedding_tokens > 0


def test_the_pipeline_answers_with_citations_through_the_api(live):
    endpoint = live()
    pipeline = RagPipeline(IMPROVED)
    assert pipeline.store.vectors.shape == (len(pipeline.chunks), 1536)
    answer = pipeline.answer("What is the sinter pressure for the SH750 die attach?")
    assert answer.source == "live"
    assert answer.citations
    paths = {request["path"] for request in endpoint.requests}
    assert paths == {"/v1/embeddings", "/v1/chat/completions"}
    assert "Estimated cost" not in llm.usage_summary()  # no prices configured in this test
    assert "embedding" in llm.usage_summary()


def test_a_document_of_your_own_is_indexed_with_the_corpus_and_cited(live, tmp_path):
    live()
    path = tmp_path / "Press notes (draft).md"
    path.write_text(
        "# Cleaning\n\nThe platen of press SP-09 is cleaned with isopropanol every Friday.\n",
        encoding="utf-8",
    )
    own = Document.from_file(path)
    pipeline = RagPipeline(IMPROVED, extra_documents=[own])
    assert len(pipeline.documents) == 47
    answer = pipeline.answer("When is the platen of press SP-09 cleaned with isopropanol?")
    assert own.doc_id in [hit.doc_id for hit in answer.hits]
    assert own.doc_id in answer.citations


def test_the_agent_calls_a_tool_although_the_model_refuses_tools_with_reasoning(live):
    endpoint = live(effort="medium")
    run = Agent(tools=["get_lot_test_results"]).run("Show the test results of lot L2604-022.")
    assert run.stop_reason == "answered"
    assert run.tools_used == ["get_lot_test_results"]
    assert llm.adaptations() == ["tools_effort"]
    efforts = [r["body"].get("reasoning_effort") for r in endpoint.requests]
    assert efforts == ["medium", "none", "none"]  # one rejected request, then adapted


def test_a_strict_model_rejects_temperature_with_reasoning_and_the_client_adapts(live):
    endpoint = live(effort="low")
    client = LLMClient()
    assert client.chat(QUESTION).text
    client.chat(QUESTION)
    assert llm.adaptations() == ["temperature"]
    assert "temperature" not in endpoint.requests[-1]["body"]
    assert len(endpoint.requests) == 3


def test_the_judge_returns_a_verdict_as_json(live):
    live()
    verdict = judge_answer("What is 2 + 2?", "4 [DS-001-B]", "4", [], LLMClient())
    assert verdict["source"] == "live"
    assert 1 <= verdict["faithfulness"] <= 5
    assert 1 <= verdict["correctness"] <= 5


def test_a_busy_endpoint_is_asked_again(live):
    endpoint = live(Rules(busy_first=2))
    assert LLMClient().chat(QUESTION).text
    assert len(endpoint.requests) == 3  # two refusals with HTTP 429, then the answer


def test_a_wrong_key_gives_a_plain_explanation(live):
    live(Rules(api_key="the-right-key"))
    with pytest.raises(Exception) as caught:
        LLMClient().chat(QUESTION)
    text = explain_error(caught.value, get_settings())
    assert "401" in text
    assert "test-key" not in text


def test_the_compatibility_report_covers_every_feature_and_holds_no_key(live, monkeypatch):
    from pe_rag.compat import compatibility_report

    live()
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_1M", "0.10")
    report = compatibility_report()
    for feature in (
        "Chat",
        "Seed",
        "Variation",
        "Chat rate limits",
        "Temperature",
        "Reasoning effort",
        "JSON schema",
        "Tool call",
        "Agent with a tool",
        "Embeddings",
        "Cited answer",
        "Refusal rule",
        "Closed-book answer",
        "Judge",
        "Estimated cost",
    ):
        assert feature in report, feature
    assert "FAILED" not in report
    assert "limit-requests 5000" in report
    assert "test-key" not in report


def test_the_compatibility_report_sends_nothing_offline(live, monkeypatch):
    from pe_rag.compat import compatibility_report

    endpoint = live()
    monkeypatch.setenv("TRAINING_OFFLINE", "1")
    report = compatibility_report()
    assert "Nothing was tested" in report
    assert endpoint.requests == []


def test_the_compatibility_report_tests_live_after_an_offline_fallback(live, monkeypatch):
    from pe_rag import config, session
    from pe_rag.compat import compatibility_report

    endpoint = live()
    monkeypatch.setattr(config, "_LOCAL_HOSTS", set())  # check the mock like a remote API
    monkeypatch.setenv("TRAINING_OFFLINE", "1")  # as the session start leaves it
    monkeypatch.setattr(session, "_REASON", "No connection to the endpoint (ConnectError).")
    report = compatibility_report()
    assert "Why offline:     No connection" in report
    for step in ("Name lookup", "Network", "HTTPS", "Key and model"):
        assert f"{step:<22}ok" in report, step
    assert "The endpoint answers now" in report
    assert "Judge" in report and "FAILED" not in report
    assert "/v1/models/mock-chat" in endpoint.lookups


def test_the_compatibility_report_shows_where_the_way_to_the_endpoint_ends(live, monkeypatch):
    from pe_rag import config, session
    from pe_rag.compat import compatibility_report

    live()
    monkeypatch.setattr(config, "_LOCAL_HOSTS", set())
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")  # nothing listens there
    monkeypatch.setenv("TRAINING_OFFLINE", "1")
    monkeypatch.setattr(session, "_REASON", "No connection to the endpoint (ConnectError).")
    report = compatibility_report()
    assert f"{'Name lookup':<22}ok" in report
    assert f"{'Network':<22}FAILED" in report
    assert f"{'Key and model':<22}FAILED" in report
    assert "Features              not tested" in report
    assert "Chat rate limits" not in report


def test_a_connection_error_names_the_error_behind_it(live):
    import httpx
    import openai

    live()
    error = openai.APIConnectionError(request=httpx.Request("GET", "https://example.invalid"))
    error.__cause__ = httpx.ConnectError("[Errno -3] Temporary failure in name resolution")
    text = explain_error(error, get_settings())
    assert text.startswith("No connection to")
    assert "ConnectError: [Errno -3] Temporary failure in name resolution" in text


def test_a_key_with_a_character_a_request_cannot_carry_is_named(live):
    live()
    error = UnicodeEncodeError("ascii", "sk-a\u2013b", 4, 5, "ordinal not in range(128)")
    assert "character that a request cannot carry" in explain_error(error, get_settings())
