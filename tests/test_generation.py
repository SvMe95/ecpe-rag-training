"""Tests for citation extraction, the answer prompt and the answer chain."""

from langchain_core.documents import Document

from pe_rag.generation import (
    ANSWER_PROMPT,
    SYSTEM_PROMPT,
    answer_chain,
    extract_citations,
    format_context,
    generate_answer,
)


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
    docs = []
    for doc_id, title, revision in (("DS-002-B", "SH1200 datasheet", "B"), ("notes", "notes", "")):
        metadata = {"doc_id": doc_id, "title": title, "revision": revision}
        docs.append(Document("Text.", id=f"{doc_id}#0", metadata=metadata))
    context = format_context(docs)
    assert "[DS-002-B] SH1200 datasheet (Rev B)\nText." in context
    assert "[notes] notes\nText." in context


def test_the_prompt_template_sends_the_system_prompt_word_for_word():
    messages = ANSWER_PROMPT.invoke({"context": "[X] x\nText.", "question": "Q?"}).to_messages()
    assert messages[0].content == SYSTEM_PROMPT
    assert messages[1].content == "Context:\n[X] x\nText.\n\nQuestion: Q?"


def test_an_answer_cites_the_document_of_its_context():
    probe = Document(
        "Probe fixture PF-7 is cleaned after every 500 test cycles.",
        id="TS-900-A#0",
        metadata={"doc_id": "TS-900-A", "title": "Probe sheet", "revision": "A"},
    )
    answer = generate_answer("How often is probe fixture PF-7 cleaned?", [probe])
    assert answer.citations == ["TS-900-A"]
    assert answer.documents == [probe]
    text = answer_chain().invoke({"context": format_context([probe]), "question": "How often?"})
    assert isinstance(text, str) and text
