"""Tests for the request adaptations of the LLM client, with a fake endpoint.

The last tests cover the JSON schema format of structured output (step W1.3).
"""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pe_rag import llm
from pe_rag.config import get_settings
from pe_rag.llm import DEVIATION_FIELDS, LLMClient, json_schema_format

MESSAGES = [{"role": "user", "content": "Name one task of a power module."}]


@pytest.fixture(autouse=True)
def fresh_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test as a new session: nothing adapted, no notes, no usage yet."""
    monkeypatch.setattr(llm, "_ADAPTED", {})
    monkeypatch.setattr(llm, "_NOTICES", set())
    llm.reset_usage()


class FakeEndpoint:
    """Stands in for the OpenAI client: rejects named parameters, records requests."""

    def __init__(self, rejected: set[str], empty_below: int = 0) -> None:
        self.rejected = rejected
        self.empty_below = empty_below
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        for name in self.rejected:
            if name in kwargs:
                raise ValueError(f"Unsupported parameter: '{name}'")
        budget = kwargs.get("max_completion_tokens", kwargs.get("max_tokens", 0))
        text = "" if budget < self.empty_below else "Switching the motor current."
        message = SimpleNamespace(content=text, tool_calls=None)
        finish = "length" if not text else "stop"
        choice = SimpleNamespace(message=message, finish_reason=finish)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return SimpleNamespace(choices=[choice], model="fake", usage=usage)


def live_client(endpoint: FakeEndpoint, **changes) -> LLMClient:
    # A fixed endpoint without reasoning effort, whatever course.env or .env say.
    fixed = {"llm_base_url": "http://fake/v1", "llm_model": "fake-model", "reasoning_effort": ""}
    settings = replace(get_settings(), offline=False, record=False, **{**fixed, **changes})
    client = LLMClient(settings)
    client._client = endpoint
    return client


def test_current_token_parameter_is_sent_first():
    endpoint = FakeEndpoint(rejected=set())
    live_client(endpoint).chat(MESSAGES)
    assert len(endpoint.requests) == 1
    assert "max_completion_tokens" in endpoint.requests[0]
    assert "max_tokens" not in endpoint.requests[0]


def test_a_rejected_parameter_is_adapted_once_per_session():
    endpoint = FakeEndpoint(rejected={"max_completion_tokens", "temperature"})
    client = live_client(endpoint)
    first = client.chat(MESSAGES)
    after_first = len(endpoint.requests)
    client.chat(MESSAGES)
    assert first.text
    assert after_first == 3  # two rejected requests, then the adapted one
    assert len(endpoint.requests) == 4  # later calls send the adapted request at once
    assert "max_tokens" in endpoint.requests[-1]
    assert "temperature" not in endpoint.requests[-1]
    assert llm.adaptations() == ["temperature", "token_limit"]


def test_a_new_client_in_the_same_session_keeps_the_adaptation():
    endpoint = FakeEndpoint(rejected={"temperature"})
    live_client(endpoint).chat(MESSAGES)
    live_client(endpoint).chat(MESSAGES)  # a second client, as in another pipeline
    assert len(endpoint.requests) == 3  # one rejected request in the whole session
    assert "temperature" not in endpoint.requests[-1]


def test_an_empty_answer_at_the_limit_raises_the_budget_once():
    endpoint = FakeEndpoint(rejected=set(), empty_below=4000)
    client = live_client(endpoint)
    first = client.chat(MESSAGES, max_tokens=300)
    client.chat(MESSAGES, max_tokens=300)
    assert first.text
    assert len(endpoint.requests) == 3
    assert endpoint.requests[-1]["max_completion_tokens"] == 4000
    assert llm.adaptations() == ["max_tokens"]


def test_a_rejected_seed_is_left_out():
    endpoint = FakeEndpoint(rejected={"seed"})
    client = live_client(endpoint)
    assert client.chat(MESSAGES, seed=7).text
    client.chat(MESSAGES, seed=7)
    assert "seed" in endpoint.requests[0]
    assert "seed" not in endpoint.requests[-1]
    assert len(endpoint.requests) == 3
    assert llm.adaptations() == ["seed"]


def test_the_configured_reasoning_effort_is_sent():
    endpoint = FakeEndpoint(rejected=set())
    live_client(endpoint, reasoning_effort="none").chat(MESSAGES)
    assert endpoint.requests[0]["reasoning_effort"] == "none"


def test_no_reasoning_effort_is_sent_unless_configured():
    endpoint = FakeEndpoint(rejected=set())
    live_client(endpoint).chat(MESSAGES)
    assert "reasoning_effort" not in endpoint.requests[0]


class PickyEndpoint(FakeEndpoint):
    """Rejects requests like a reasoning model: by effort value and for tool calls."""

    def __init__(self, efforts: tuple[str, ...], tools_need_none: bool = False) -> None:
        super().__init__(rejected=set())
        self.efforts = efforts
        self.tools_need_none = tools_need_none

    def create(self, **kwargs):
        effort = kwargs.get("reasoning_effort", "medium")
        if effort not in self.efforts:
            self.requests.append(kwargs)
            listed = ", ".join(f"'{e}'" for e in self.efforts)
            raise ValueError(
                f"Unsupported value: 'reasoning_effort' does not support '{effort}' with "
                f"this model. Supported values are: {listed}."
            )
        if self.tools_need_none and kwargs.get("tools") and effort != "none":
            self.requests.append(kwargs)
            raise ValueError(
                "Function tools are not supported in /v1/chat/completions when "
                "reasoning_effort is not 'none'."
            )
        return super().create(**kwargs)


def test_a_rejected_reasoning_effort_is_replaced_by_the_lowest_supported_one():
    endpoint = PickyEndpoint(efforts=("low", "medium", "high"))
    client = live_client(endpoint, reasoning_effort="none")
    assert client.chat(MESSAGES).text
    client.chat(MESSAGES)
    assert [r["reasoning_effort"] for r in endpoint.requests] == ["none", "low", "low"]
    assert llm.adaptations() == ["reasoning_effort"]


def test_tool_calls_switch_reasoning_off_when_the_model_demands_it():
    endpoint = PickyEndpoint(efforts=("none", "low", "medium"), tools_need_none=True)
    client = live_client(endpoint)  # no effort configured: the model's default applies
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    assert client.chat(MESSAGES, tools=tools).text
    client.chat(MESSAGES)  # a request without tools keeps the default
    assert endpoint.requests[1]["reasoning_effort"] == "none"
    assert "reasoning_effort" not in endpoint.requests[2]
    assert llm.adaptations() == ["tools_effort"]


def test_an_unknown_error_is_not_swallowed():
    endpoint = FakeEndpoint(rejected={"messages"})
    with pytest.raises(ValueError, match="messages"):
        live_client(endpoint).chat(MESSAGES)
    assert len(endpoint.requests) == 1


def test_usage_counts_live_requests_and_estimates_the_cost():
    endpoint = FakeEndpoint(rejected={"temperature"})
    client = live_client(endpoint, price_input=1.0, price_output=2.0)
    client.chat(MESSAGES)
    client.chat(MESSAGES)
    used = llm.usage()
    assert (used.chat_requests, used.prompt_tokens, used.completion_tokens) == (2, 20, 10)
    summary = llm.usage_summary(client.settings)
    assert "2 chat" in summary
    assert "0.0000 USD" in summary  # 20 and 10 tokens at 1 and 2 USD per million


def test_usage_summary_without_live_requests_says_so():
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


def test_json_schema_format_asks_for_exactly_the_given_fields():
    response_format = json_schema_format("deviation_record", DEVIATION_FIELDS)
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "deviation_record"
    assert response_format["json_schema"]["strict"] is True
    schema = response_format["json_schema"]["schema"]
    assert schema["properties"] == DEVIATION_FIELDS
    assert schema["required"] == list(DEVIATION_FIELDS)
    assert schema["additionalProperties"] is False


def test_the_deviation_record_has_the_schema_fields_and_a_number_offline():
    note = "Lot L2604-022 of the SH1200 shows delamination. 14 modules affected, lot stopped."
    client = LLMClient(replace(get_settings(), offline=True))
    reply = client.chat(
        [{"role": "user", "content": note}],
        response_format=json_schema_format("deviation_record", DEVIATION_FIELDS),
    )
    record = json.loads(reply.text)
    assert set(record) == set(DEVIATION_FIELDS)
    assert record["lot_id"] == "L2604-022"
    assert record["affected_units"] == 14
