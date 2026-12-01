"""Tests for chunking: sizes, tables kept whole, headings and context headers."""

from pathlib import Path

from pe_rag.chunking import (
    add_context_header,
    fixed_size_chunks,
    split_sections,
    structure_aware_chunks,
)
from pe_rag.ingestion import Document, table_to_markdown

TABLE = table_to_markdown([["Parameter", "Value"], ["Pressure", "20 MPa"], ["Time", "180 s"]])


def make_doc(text: str, revision: str = "B") -> Document:
    return Document(
        doc_id=f"PS-999-{revision}",
        title="Test specification",
        doc_type="process_specification",
        fmt="md",
        products=["SH750"],
        revision=revision,
        valid_from="2026-01-01",
        has_table=True,
        has_figure=False,
        path=Path("test.md"),
        text=text,
    )


def test_fixed_size_chunks_respect_the_size_limit():
    chunks = fixed_size_chunks(make_doc("word " * 500), size=200, overlap=0)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)


def test_structure_aware_chunks_keep_a_table_in_one_piece():
    filler = "Explanation of the process. " * 30
    text = f"## 1 Scope\n{filler}\n\n## 2 Parameters\n{TABLE}\n\n## 3 Notes\n{filler}"
    chunks = structure_aware_chunks(make_doc(text), max_chars=900)
    assert len(chunks) > 1
    assert sum(TABLE in c.text for c in chunks) == 1


def test_structure_aware_chunks_merge_short_sections():
    text = "## 1 Purpose\nShort.\n\n## 2 Scope\nAlso short."
    chunks = structure_aware_chunks(make_doc(text), max_chars=1200)
    assert len(chunks) == 1
    assert "Purpose" in chunks[0].text and "Scope" in chunks[0].text


def test_split_sections_recognises_8d_headings():
    sections = split_sections("D2 Problem description\nText.\nD5 to D8 Actions and closure\nMore.")
    assert [heading for heading, _ in sections] == [
        "D2 Problem description",
        "D5 to D8 Actions and closure",
    ]


def test_context_header_names_document_and_revision():
    chunk = fixed_size_chunks(make_doc("Sinter pressure 20 MPa."), size=800)[0]
    text = add_context_header(chunk).text
    assert "PS-999-B" in text
    assert "Rev B" in text


def test_structure_aware_chunks_do_not_repeat_the_heading():
    text = "## 1 Scope\nThe scope of this test specification.\n\n## 2 Limits\nShort text."
    chunk = structure_aware_chunks(make_doc(text), max_chars=1200)[0]
    assert chunk.text.count("1 Scope") == 1


def test_every_part_of_a_split_section_starts_with_its_heading():
    lines = "\n".join(f"Step {i}: a process instruction of moderate length." for i in range(60))
    chunks = structure_aware_chunks(make_doc(f"## 3 Process\n{lines}"), max_chars=600)
    assert len(chunks) > 1
    assert all(c.text.startswith("3 Process\n") for c in chunks)
    assert all(c.text.count("3 Process") == 1 for c in chunks)
