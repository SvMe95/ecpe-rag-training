"""Tests for citation extraction and the answer prompt."""

from pe_rag.chunking import Chunk
from pe_rag.generation import SYSTEM_PROMPT, extract_citations, format_context
from pe_rag.vectorstore import SearchHit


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


def test_a_document_of_your_own_is_cited_by_its_file_name():
    text = "A chunk is a piece of a document [Glossary]. See also [DS-002-B; notes_2026]."
    known = ["glossary", "notes_2026"]
    assert extract_citations(text, known) == ["glossary", "DS-002-B", "notes_2026"]
    assert extract_citations(text) == ["DS-002-B"]


def test_a_context_block_names_a_revision_only_if_the_document_has_one():
    hits = []
    for doc_id, title, revision in (("DS-002-B", "SH1200 datasheet", "B"), ("notes", "notes", "")):
        metadata = {"doc_id": doc_id, "title": title, "revision": revision}
        hits.append(SearchHit(Chunk(f"{doc_id}#0", doc_id, "Text.", metadata), 1.0, 1, "given"))
    context = format_context(hits)
    assert "[DS-002-B] SH1200 datasheet (Rev B)\nText." in context
    assert "[notes] notes\nText." in context
