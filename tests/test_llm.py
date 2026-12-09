"""Tests for the chat model of the course, its usage counter and structured output (W1.3).

The requests go to the mock endpoint of ``conftest.py``, which records what it received.
"""

from dataclasses import replace

import pytest

from pe_rag import llm
from pe_rag.config import get_settings
from pe_rag.llm import DEVIATION_FIELDS, get_chat_model, json_schema
from pe_rag.tools import TOOLS
from pe_rag.tracing import Tracer

QUESTION = "Name one task of a power module."


@pytest.fixture(autouse=True)
def fresh_usage() -> None:
    """Start every test with an empty usage counter."""
    llm.reset_usage()


def last_chat(endpoint) -> dict:
    return [r for r in endpoint.requests if r["path"].endswith("/chat/completions")][-1]["body"]


def test_the_configured_reasoning_effort_and_temperature_zero_are_sent(mock_endpoint):
    get_chat_model().invoke(QUESTION)
    body = last_chat(mock_endpoint)
    assert body["reasoning_effort"] == "none"
    assert body["temperature"] == 0.0
    assert body["model"] == "mock-chat"


def test_no_reasoning_effort_is_sent_unless_configured(mock_endpoint):
    settings = replace(get_settings(), reasoning_effort="")
    get_chat_model(settings, temperature=None).invoke(QUESTION)
    body = last_chat(mock_endpoint)
    assert "reasoning_effort" not in body
    assert "temperature" not in body


def test_tool_calls_stay_on_the_chat_completions_interface(mock_endpoint):
    model = get_chat_model().bind_tools([TOOLS["get_lot_test_results"]])
    reply = model.invoke("Show the end-of-line test results of lot L2604-022.")
    assert mock_endpoint.requests[-1]["path"].endswith("/chat/completions")
    assert reply.tool_calls[0]["name"] == "get_lot_test_results"
    assert reply.tool_calls[0]["args"] == {"lot_id": "L2604-022"}


def test_usage_counts_requests_of_models_chains_and_batches():
    model = get_chat_model()
    model.invoke(QUESTION)
    model.batch([QUESTION, QUESTION])
    used = llm.usage()
    assert used.chat_requests == 3
    assert used.prompt_tokens > 0 and used.completion_tokens > 0
    assert "3 chat" in llm.usage_summary()


def test_estimate_cost_uses_the_list_prices_of_the_settings():
    priced = replace(get_settings(), price_input=0.10, price_output=0.50, price_embedding=0.02)
    assert llm.estimate_cost(1_000_000, 0, settings=priced) == pytest.approx(0.10)
    assert llm.estimate_cost(30, 60, settings=priced) == pytest.approx(0.000033)
    assert llm.estimate_cost(0, 0, 1_000_000, settings=priced) == pytest.approx(0.02)
    unpriced = replace(get_settings(), price_input=0.0, price_output=0.0, price_embedding=0.0)
    assert llm.estimate_cost(30, 60, settings=unpriced) is None


def test_usage_summary_without_requests_says_so():
    assert "nothing was billed" in llm.usage_summary()


def test_error_explanations_never_repeat_a_key():
    class AuthenticationError(Exception):
        status_code = 401

    # The made-up keys are put together here, so that no file holds a text that looks like a key.
    short_key, long_key = "sk-" + "abc123456789", "sk-" + "proj-1234567890abcdef"
    text = llm.explain_error(AuthenticationError(f"Incorrect API key provided: {short_key}"))
    assert "401" in text
    assert "sk-abc" not in text
    other = llm.explain_error(ValueError(f"bad request with {long_key} inside"))
    assert "sk-proj" not in other
    assert "[removed]" in other


def test_json_schema_asks_for_exactly_the_given_fields():
    schema = json_schema("deviation_record", DEVIATION_FIELDS)
    assert schema["title"] == "deviation_record"
    assert schema["properties"] == DEVIATION_FIELDS
    assert schema["required"] == list(DEVIATION_FIELDS)
    assert schema["additionalProperties"] is False


def test_the_deviation_record_has_the_schema_fields_and_a_number(mock_endpoint):
    note = "Lot L2604-022 of the SH1200 shows delamination. 14 modules affected, lot stopped."
    schema = json_schema("deviation_record", DEVIATION_FIELDS)
    structured = get_chat_model().with_structured_output(schema, method="json_schema", strict=True)
    record = structured.invoke(note)
    response_format = last_chat(mock_endpoint)["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "deviation_record"
    assert response_format["json_schema"]["strict"] is True
    assert set(record) == set(DEVIATION_FIELDS)
    assert record["lot_id"] == "L2604-022"
    assert record["affected_units"] == 14


def test_further_callbacks_run_besides_the_usage_counter():
    tracer = Tracer()
    model = get_chat_model(callbacks=[tracer])
    assert model.callbacks == [llm.USAGE_COUNTER, tracer]
    model.invoke(QUESTION)
    assert llm.usage().chat_requests == 1
    assert [event.kind for event in tracer.events] == ["llm"]
