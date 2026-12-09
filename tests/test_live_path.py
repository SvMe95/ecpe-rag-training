"""The live path from the first to the last request, against a mock endpoint.

No test here needs network access: ``mock_endpoint`` answers on this computer over real
HTTP, as strictly as a reasoning model in the cloud. The tests cover the request format,
embeddings through the API, the settings of the course model and the error messages.
"""

import pytest
from mock_endpoint import PROFILES, MockEndpoint, Rules

from pe_rag import embeddings, llm
from pe_rag.agent import Agent
from pe_rag.config import get_settings
from pe_rag.embeddings import get_embeddings
from pe_rag.evaluation import evaluate_retrieval, judge_answer, load_testset
from pe_rag.llm import explain_error, get_chat_model
from pe_rag.pipeline import IMPROVED, RagPipeline
from pe_rag.reranking import llm_reranker

QUESTION = "Name one task of a power module."


@pytest.fixture
def live(monkeypatch, tmp_path):
    """Return a function that starts a mock endpoint and points the settings at it."""
    started = []

    def start(rules: Rules = PROFILES["strict"], effort: str = "none") -> MockEndpoint:
        endpoint = MockEndpoint(rules).start()
        started.append(endpoint)
        monkeypatch.setenv("LLM_BASE_URL", endpoint.base_url)
        monkeypatch.setenv("LLM_API_KEY", "test-key")
        monkeypatch.setenv("LLM_MODEL", "mock-chat")
        monkeypatch.setenv("EMBEDDING_MODEL", "mock-embedding")
        monkeypatch.setenv("LLM_REASONING_EFFORT", effort)
        return endpoint

    monkeypatch.setattr(embeddings, "INDEX_DIR", tmp_path)  # keep the real cache clean
    llm.reset_usage()
    yield start
    for endpoint in started:
        endpoint.stop()


def chats(endpoint: MockEndpoint) -> list[dict]:
    return [r["body"] for r in endpoint.requests if r["path"] == "/v1/chat/completions"]


def test_a_chat_request_travels_over_http_and_is_counted(live):
    endpoint = live()
    reply = get_chat_model().invoke(QUESTION)
    assert reply.text and "[STUB]" not in reply.text
    assert reply.response_metadata["model_name"] == "mock-chat-2026-11-30"
    assert reply.usage_metadata["input_tokens"] > 0
    body = endpoint.requests[0]["body"]
    assert endpoint.requests[0]["key_sent"]
    assert body["reasoning_effort"] == "none"
    assert body["temperature"] == 0.0
    assert llm.usage().chat_requests == 1


def test_embeddings_come_from_the_api_and_are_cached(live):
    endpoint = live()
    texts = ["The sinter pressure is 20 MPa.", "Sintering uses a pressure of 20 MPa.", "Lunch."]
    vectors = get_embeddings().embed_documents(texts)
    assert len(vectors) == 3 and len(vectors[0]) == 1536

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert dot(vectors[0], vectors[1]) > dot(vectors[0], vectors[2])
    sent = len(endpoint.requests)
    assert get_embeddings().embed_documents(texts) == vectors  # new embeddings read the cache
    assert len(endpoint.requests) == sent
    assert llm.usage().embedding_requests == 1
    assert llm.usage().embedding_tokens > 0


def test_the_pipeline_answers_with_citations_through_the_api(live):
    endpoint = live()
    pipeline = RagPipeline(IMPROVED)
    assert len(pipeline.store.store) == len(pipeline.chunks) == 104
    answer = pipeline.answer("What is the sinter pressure for the SH750 die attach?")
    assert answer.citations
    paths = {request["path"] for request in endpoint.requests}
    assert paths == {"/v1/embeddings", "/v1/chat/completions"}
    assert "Estimated cost" not in llm.usage_summary()  # no prices configured in this test
    assert "embedding" in llm.usage_summary()


def test_the_chain_of_the_pipeline_sends_the_same_request_as_answer(live):
    endpoint = live()
    pipeline = RagPipeline(IMPROVED)
    question = "What is the sinter pressure for the SH750 die attach?"
    text = pipeline.chain().invoke(question)
    pipeline.answer(question)
    first, second = chats(endpoint)[-2:]
    assert first["messages"] == second["messages"]
    assert text == pipeline.answer(question).text


def test_the_course_model_reranks_the_candidates_of_several_questions_at_once(live):
    endpoint = live()
    pipeline = RagPipeline(IMPROVED, reranker=llm_reranker())
    rows = evaluate_retrieval(pipeline.retrieve, load_testset()[:8], k=5, workers=4)
    assert len(chats(endpoint)) == len(rows) > 0
    names = {body["response_format"]["json_schema"]["name"] for body in chats(endpoint)}
    assert names == {"RankDocuments"}
    assert llm.usage().chat_requests == len(rows)
    assert all(row["hit_rate"] in (0.0, 1.0) for row in rows)


def test_the_agent_calls_a_tool_on_a_strict_model_with_the_course_settings(live):
    endpoint = live()
    run = Agent(tools=["get_lot_test_results"]).run("Show the test results of lot L2604-022.")
    assert run.stop_reason == "answered"
    assert run.tools_used == ["get_lot_test_results"]
    assert {body["reasoning_effort"] for body in chats(endpoint)} == {"none"}


def test_a_setting_the_model_rejects_is_explained_with_the_setting_to_change(live):
    live(effort="low")  # a strict model takes a temperature only without reasoning
    with pytest.raises(Exception) as caught:
        get_chat_model().invoke(QUESTION)
    text = explain_error(caught.value, get_settings())
    assert text.startswith("The model mock-chat rejected the request (400): Unsupported")
    assert "LLM_REASONING_EFFORT" in text


def test_the_judge_returns_a_verdict_as_json(live):
    live()
    verdict = judge_answer("What is 2 + 2?", "4 [DS-001-B]", "4", [])
    assert 1 <= verdict["faithfulness"] <= 5
    assert 1 <= verdict["correctness"] <= 5


def test_a_busy_endpoint_is_asked_again(live):
    endpoint = live(Rules(busy_first=2))
    assert get_chat_model().invoke(QUESTION).text
    assert len(endpoint.requests) == 3  # two refusals with HTTP 429, then the answer


def test_a_wrong_key_gives_a_plain_explanation(live):
    live(Rules(api_key="the-right-key"))
    with pytest.raises(Exception) as caught:
        get_chat_model().invoke(QUESTION)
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
        "Variation",
        "Chat rate limits",
        "First-token odds",
        "Reasoning effort",
        "JSON schema",
        "Tool call",
        "Agent with a tool",
        "Embeddings",
        "Embedding rate limits",
        "Cited answer",
        "Refusal rule",
        "Closed-book answer",
        "Judge",
        "Estimated cost",
        "langchain-openai",
    ):
        assert feature in report, feature
    assert "FAILED" not in report
    assert "limit-requests 5000" in report
    assert "test-key" not in report


def test_the_compatibility_report_sends_nothing_without_a_key(live, monkeypatch):
    from pe_rag import config
    from pe_rag.compat import compatibility_report

    endpoint = live()
    monkeypatch.setattr(config, "_LOCAL_HOSTS", set())  # check the mock like a remote API
    monkeypatch.setattr(config, "ENV_PATH", config.PROJECT_ROOT / "no.env")
    monkeypatch.delenv("LLM_API_KEY")
    report = compatibility_report()
    assert "Nothing was tested" in report
    assert endpoint.requests == []


def test_the_compatibility_report_shows_where_the_way_to_the_endpoint_ends(live, monkeypatch):
    from pe_rag import config
    from pe_rag.compat import compatibility_report

    live()
    monkeypatch.setattr(config, "_LOCAL_HOSTS", set())
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")  # nothing listens there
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
    error = UnicodeEncodeError("ascii", "sk-a–b", 4, 5, "ordinal not in range(128)")
    assert "character that a request cannot carry" in explain_error(error, get_settings())
