"""Tests for the start of a notebook session: the key, its check and clear messages."""

import pytest
from mock_endpoint import MockEndpoint, Rules

from pe_rag import config, session


@pytest.fixture
def endpoint(monkeypatch, tmp_path):
    """A mock endpoint that only accepts one key; the settings point at it, without a key."""
    server = MockEndpoint(Rules(api_key="right-key")).start()
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", server.base_url)
    # Treat the mock as a remote endpoint: a local one would need no key and no check.
    monkeypatch.setattr(config, "_LOCAL_HOSTS", set())
    monkeypatch.setenv("LLM_MODEL", "mock-chat")
    monkeypatch.setattr(config, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(config, "_KEY_SOURCE", "")
    yield server
    server.stop()
    config.os.environ.pop(
        "LLM_API_KEY", None
    )  # a key the session stored must not reach other tests


def typed(monkeypatch, key):
    """Let the hidden input field return ``key``; None means that no input is possible."""

    def answer(prompt):
        if key is None:
            raise RuntimeError("this frontend does not support input requests")
        return key

    monkeypatch.setattr(config.getpass, "getpass", answer)


def test_a_typed_key_starts_the_session(endpoint, monkeypatch):
    typed(monkeypatch, "right-key")
    settings = session.start_session()
    assert settings.llm_api_key == "right-key"
    assert endpoint.lookups == ["/v1/models/mock-chat"]  # the key was checked, free of charge


def test_without_a_key_the_cell_stops_and_a_second_run_checks_again(endpoint, monkeypatch):
    typed(monkeypatch, None)
    with pytest.raises(session.SessionError, match="No API key"):
        session.start_session()
    assert endpoint.lookups == []  # nothing was sent
    typed(monkeypatch, "right-key")
    assert session.start_session().llm_api_key == "right-key"


def test_a_wrong_key_is_explained_and_forgotten(endpoint, monkeypatch):
    typed(monkeypatch, "wrong-key")
    with pytest.raises(session.SessionError) as error:
        session.start_session()
    assert "401" in str(error.value) and "wrong-key" not in str(error.value)
    assert "LLM_API_KEY" not in config.os.environ
    typed(monkeypatch, "right-key")
    assert session.start_session().llm_api_key == "right-key"


def test_an_unreachable_endpoint_stops_the_cell_and_keeps_the_key(endpoint, monkeypatch):
    typed(monkeypatch, "right-key")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")  # nothing listens on this port
    with pytest.raises(session.SessionError) as error:
        session.start_session()
    message = str(error.value)
    assert "No connection" in message and "Run this cell again" in message
    assert "ConnectError" in message  # the error behind the connection error is named
    monkeypatch.setenv("LLM_BASE_URL", endpoint.base_url)
    monkeypatch.setattr(config.getpass, "getpass", lambda prompt: pytest.fail("asked again"))
    assert session.start_session().llm_api_key == "right-key"  # the key of the first run


def test_a_key_with_a_line_break_or_a_hidden_space_still_works(endpoint, monkeypatch):
    typed(monkeypatch, ' "right-​key\n" ')  # as a copy from a mail can look
    settings = session.start_session()
    assert settings.llm_api_key == "right-key"
