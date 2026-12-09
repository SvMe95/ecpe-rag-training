"""Tests for the settings: where they come from and when a live request is possible."""

import pytest

from pe_rag import config

KEYS = [
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "EMBEDDING_MODEL",
    "EMBEDDING_BASE_URL",
    "LLM_REASONING_EFFORT",
]


@pytest.fixture
def files(tmp_path, monkeypatch):
    """Point the settings at two files in a temporary folder and clear the environment."""
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(config, "COURSE_ENV_PATH", tmp_path / "course.env")
    monkeypatch.setattr(config, "_KEY_SOURCE", "")
    (tmp_path / "course.env").write_text(
        "LLM_BASE_URL=https://api.example.com/v1\nLLM_MODEL=course-chat\n"
        "EMBEDDING_MODEL=course-embedding\nLLM_REASONING_EFFORT=none\n"
        "LLM_PRICE_INPUT_PER_1M=0.10\n"
    )
    return tmp_path


def test_course_settings_apply_when_nothing_else_names_an_endpoint(files):
    settings = config.get_settings()
    assert settings.origin == "course.env"
    assert settings.llm_model == "course-chat"
    assert settings.embedding_model == "course-embedding"
    assert settings.reasoning_effort == "none"
    assert settings.price_input == 0.10
    assert settings.has_endpoint
    assert not settings.can_call  # a remote endpoint without a key


def test_a_key_in_dot_env_combines_with_the_course_settings(files):
    (files / ".env").write_text("LLM_API_KEY= 'secret-key' \nLLM_MODEL=\n")
    settings = config.get_settings()
    assert settings.origin == "course.env"
    assert settings.llm_api_key == "secret-key"  # spaces and quotes removed
    assert settings.llm_model == "course-chat"  # an empty value counts as not set
    assert settings.can_call


def test_an_own_endpoint_switches_the_course_settings_off(files):
    (files / ".env").write_text("LLM_BASE_URL=http://localhost:8080/v1\nLLM_MODEL=own-model\n")
    settings = config.get_settings()
    assert settings.origin == ".env"
    assert settings.llm_model == "own-model"
    assert settings.embedding_model == ""  # not taken from course.env: an own endpoint sets its own
    assert settings.reasoning_effort == ""
    assert settings.is_local_endpoint
    assert settings.can_call  # a local endpoint needs no key


def test_the_environment_wins_over_both_files(files, monkeypatch):
    (files / ".env").write_text("LLM_BASE_URL=http://localhost:8080/v1\nLLM_MODEL=own-model\n")
    monkeypatch.setenv("LLM_MODEL", "from-the-shell")
    settings = config.get_settings()
    assert settings.llm_model == "from-the-shell"
    assert settings.llm_base_url == "http://localhost:8080/v1"


def test_find_api_key_reads_a_hidden_input_and_keeps_it_out_of_the_summary(files, monkeypatch):
    monkeypatch.setattr(config.getpass, "getpass", lambda prompt: "  typed-key  ")
    assert config.find_api_key() == "the hidden input field"
    settings = config.get_settings()
    assert settings.llm_api_key == "typed-key"
    summary = config.describe_settings(settings)
    assert "typed-key" not in summary
    assert "set, from the hidden input field" in summary


def test_find_api_key_without_any_key_leaves_the_session_without_one(files, monkeypatch):
    def no_input(prompt):
        raise RuntimeError("this frontend does not support input requests")

    monkeypatch.setattr(config.getpass, "getpass", no_input)
    assert config.find_api_key() == ""
    assert not config.get_settings().can_call


def test_find_api_key_never_asks_for_a_local_endpoint(files, monkeypatch):
    (files / ".env").write_text("LLM_BASE_URL=http://localhost:8080/v1\nLLM_MODEL=own-model\n")
    monkeypatch.setattr(config.getpass, "getpass", lambda prompt: pytest.fail("asked for a key"))
    assert config.find_api_key() == ""
    assert "not needed for a local endpoint" in config.describe_settings()


def test_a_copied_key_loses_quotes_line_breaks_and_invisible_characters():
    from pe_rag.config import _clean_key

    assert _clean_key(' "sk-proj-ab\u200bc\n de\u00a0f" ') == "sk-proj-abcdef"
