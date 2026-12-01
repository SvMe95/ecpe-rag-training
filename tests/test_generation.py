"""Tests for citation extraction and the answer prompt."""

from pe_rag.generation import SYSTEM_PROMPT, extract_citations


def test_single_citations_in_order_of_first_use():
    text = "Tj max is 175 °C [DS-002-B]. Paste [PS-101-C]. Again [DS-002-B]."
    assert extract_citations(text) == ["DS-002-B", "PS-101-C"]


def test_combined_citations_in_one_bracket():
    assert extract_citations("Both apply [DS-002-B, AN-001-A].") == ["DS-002-B", "AN-001-A"]
    assert extract_citations("See [DS-002-B; 8D-302-A].") == ["DS-002-B", "8D-302-A"]


def test_brackets_without_document_ids_give_no_citations():
    assert extract_citations("No source [see above], no ID.") == []


def test_prompt_describes_the_context_as_it_is_written():
    assert "numbered" not in SYSTEM_PROMPT
    assert "starts with its document ID" in SYSTEM_PROMPT
