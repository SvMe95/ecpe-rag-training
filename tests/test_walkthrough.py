"""Tests for the code viewer of the walkthrough notebooks."""

from __future__ import annotations

import pytest

from pe_rag.walkthrough import locate, show_code


def test_locate_finds_a_method_inside_a_class() -> None:
    path, first, last = locate("llm", "LLMClient.chat")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert path.name == "llm.py"
    assert lines[first - 1].strip().startswith("def chat(")
    assert last > first


def test_locate_finds_a_constant() -> None:
    path, first, last = locate("generation", "ABSTAIN")
    assert path.read_text(encoding="utf-8").splitlines()[first - 1].startswith("ABSTAIN =")
    assert first == last


def test_locate_rejects_unknown_names() -> None:
    with pytest.raises(LookupError):
        locate("llm", "LLMClient.no_such_method")
    with pytest.raises(LookupError):
        locate("no_such_module", "anything")


def test_show_code_prints_path_line_numbers_and_a_cut_note(
    capsys: pytest.CaptureFixture[str],
) -> None:
    show_code("evaluation", "recall_at_k", max_lines=2)
    out = capsys.readouterr().out
    assert out.startswith("src/pe_rag/evaluation.py, lines ")
    assert "def recall_at_k(" in out
    assert "more lines: open src/pe_rag/evaluation.py at line" in out
