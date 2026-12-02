"""Tests for the start of a notebook session: key, live mode and the offline fallback."""

import pytest
from mock_endpoint import MockEndpoint, Rules

from pe_rag import config, session


@pytest.fixture
def endpoint(monkeypatch, tmp_path):
    """A mock endpoint that only accepts one key; the settings point at it, without a key."""
    server = MockEndpoint(Rules(api_key="right-key")).start()
    for name in ("LLM_API_KEY", "TRAINING_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_BASE_URL", server.base_url)
    # Treat the mock as a remote endpoint: a local one would need no key and no check.
    monkeypatch.setattr(config, "_LOCAL_HOSTS", set())
    monkeypatch.setenv("LLM_MODEL", "mock-chat")
    monkeypatch.setattr(config, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(config, "_KEY_SOURCE", "")
    monkeypatch.setattr(session, "_SET_BY_SESSION", False)
    monkeypatch.setattr(session, "_REASON", "")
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


def test_a_typed_key_gives_a_live_session(endpoint, monkeypatch):
    typed(monkeypatch, "right-key")
    settings = session.start_session()
    assert not settings.offline
    assert settings.llm_api_key == "right-key"
    assert endpoint.lookups == ["/v1/models/mock-chat"]  # the key was checked, free of charge


def test_without_a_key_the_session_is_offline_and_a_second_run_decides_again(
    endpoint, monkeypatch, capsys
):
    typed(monkeypatch, None)
    assert session.start_session().offline
    assert "No API key" in capsys.readouterr().out
    typed(monkeypatch, "right-key")
    assert not session.start_session().offline


def test_a_wrong_key_is_explained_and_forgotten(endpoint, monkeypatch, capsys):
    typed(monkeypatch, "wrong-key")
    settings = session.start_session()
    out = capsys.readouterr().out
    assert settings.offline
    assert "401" in out and "wrong-key" not in out
    assert "LLM_API_KEY" not in config.os.environ
    typed(monkeypatch, "right-key")
    assert not session.start_session().offline


def test_plan_b_is_switched_on_and_off_by_the_argument(endpoint, monkeypatch):
    typed(monkeypatch, "right-key")
    assert session.start_session(offline=True).offline
    assert endpoint.lookups == []  # nothing was sent
    assert not session.start_session(offline=False).offline


def test_an_offline_mode_set_outside_is_respected(endpoint, monkeypatch):
    monkeypatch.setenv("TRAINING_OFFLINE", "1")
    monkeypatch.setattr(config.getpass, "getpass", lambda prompt: pytest.fail("asked for a key"))
    assert session.start_session().offline
    assert session.start_session().offline  # and stays, however often the cell runs
    assert endpoint.lookups == []


def test_an_unreachable_endpoint_gives_an_offline_session_and_keeps_the_key(
    endpoint, monkeypatch, capsys
):
    typed(monkeypatch, "right-key")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")  # nothing listens on this port
    settings = session.start_session()
    out = capsys.readouterr().out
    assert settings.offline
    assert "No connection" in out and "Run this cell again" in out
    # The reason names the error behind the connection error and appears in the summary.
    assert "ConnectError" in session.offline_reason()
    assert f"Why offline:     {session.offline_reason()}" in config.describe_settings(settings)
    monkeypatch.setenv("LLM_BASE_URL", endpoint.base_url)
    monkeypatch.setattr(config.getpass, "getpass", lambda prompt: pytest.fail("asked again"))
    assert not session.start_session().offline  # the key of the first run is still there


def test_a_key_with_a_line_break_or_a_hidden_space_still_works(endpoint, monkeypatch):
    typed(monkeypatch, ' "right-\u200bkey\n" ')  # as a copy from a mail can look
    settings = session.start_session()
    assert not settings.offline
    assert settings.llm_api_key == "right-key"


def test_the_reason_names_plan_b_and_is_empty_in_a_live_session(endpoint, monkeypatch):
    typed(monkeypatch, "right-key")
    settings = session.start_session(offline=True)
    assert session.offline_reason() == session.PLAN_B
    assert "Why offline:     plan B" in config.describe_settings(settings)
    settings = session.start_session()
    assert session.offline_reason() == ""
    assert "Why offline" not in config.describe_settings(settings)
