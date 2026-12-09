"""Tests for chunking: the three LangChain splitters, tables, headings and context headers."""

import pytest
from langchain_core.documents import Document

from pe_rag.chunking import (
    add_context_header,
    chunk_documents,
    find_headings,
    get_splitter,
    table_rows_cut,
    table_rows_without_header,
)
from pe_rag.ingestion import load_documents, table_to_markdown

TABLE = table_to_markdown([["Parameter", "Value"], ["Pressure", "20 MPa"], ["Time", "180 s"]])


def make_doc(text: str, revision: str = "B") -> Document:
    doc_id = f"PS-999-{revision}"
    metadata = {
        "doc_id": doc_id,
        "doc_number": "PS-999",
        "title": "Test specification",
        "doc_type": "process_specification",
        "products": ["SH750"],
        "revision": revision,
        "valid_from": "2026-01-01",
        "is_current": True,
        "source": "test.md",
    }
    return Document(id=doc_id, page_content=text, metadata=metadata)


def test_fixed_size_chunks_respect_the_size_limit_and_cut_through_words():
    chunks = chunk_documents([make_doc("word " * 500)], "fixed", size=202)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 202 for c in chunks)
    assert any(not c.page_content.endswith("word") for c in chunks[:-1])


def test_chunks_are_numbered_per_document_and_keep_the_metadata():
    docs = [make_doc("first " * 300, "A"), make_doc("second " * 300, "B")]
    chunks = chunk_documents(docs, "fixed", size=500)
    assert [c.id for c in chunks[:2]] == ["PS-999-A#0", "PS-999-A#1"]
    assert all(c.id == c.metadata["chunk_id"] for c in chunks)
    assert chunks[-1].metadata["doc_id"] == "PS-999-B"
    assert chunks[-1].metadata["products"] == ["SH750"]


def test_structure_chunks_keep_a_table_in_one_piece():
    filler = "Explanation of the process. " * 30
    text = f"## 1 Scope\n{filler}\n\n## 2 Parameters\n{TABLE}\n\n## 3 Notes\n{filler}"
    chunks = chunk_documents([make_doc(text)], "structure", size=900)
    assert len(chunks) > 1
    assert sum(TABLE in c.page_content for c in chunks) == 1


def test_structure_chunks_join_short_sections():
    text = "## 1 Purpose\nShort.\n\n## 2 Scope\nAlso short."
    chunks = chunk_documents([make_doc(text)], "structure", size=1200)
    assert len(chunks) == 1
    assert "Purpose" in chunks[0].page_content and "Scope" in chunks[0].page_content


def test_a_section_starts_a_new_chunk_with_its_heading():
    filler = "A sentence about the process window. " * 20
    text = f"1 Scope\n{filler}\n2 Process window\n{filler}"
    chunks = chunk_documents([make_doc(text)], "structure", size=1000)
    assert [c.page_content.splitlines()[0] for c in chunks] == ["1 Scope", "2 Process window"]
    assert [c.metadata["heading"] for c in chunks] == ["1 Scope", "2 Process window"]


def test_find_headings_recognises_8d_headings():
    text = "D2 Problem description\nText.\nD5 to D8 Actions and closure\nMore."
    assert find_headings(text) == [
        "D2 Problem description",
        "D5 to D8 Actions and closure",
    ]


def test_context_header_names_document_and_revision():
    chunk = chunk_documents([make_doc("Sinter pressure 20 MPa.")], "fixed", size=800)[0]
    enriched = add_context_header(chunk)
    assert "PS-999-B" in enriched.page_content
    assert "Rev B" in enriched.page_content
    assert enriched.id == chunk.id and enriched.metadata == chunk.metadata


def test_a_table_longer_than_a_chunk_is_split_between_rows():
    rows = [["Term", "Meaning"]]
    rows += [[f"Term {i}", "A sentence that explains the term. " * 3] for i in range(40)]
    text = f"## 1 Terms\n{table_to_markdown(rows)}"
    chunks = chunk_documents([make_doc(text)], "structure", size=800)
    assert len(chunks) > 3
    assert all(len(c.page_content) <= 800 for c in chunks)
    assert table_rows_cut(chunks) == 0
    joined = "\n".join(c.page_content for c in chunks)
    assert all(joined.count(f"| Term {i} |") == 1 for i in range(40))  # no row lost or doubled
    # Only the first part keeps the header row: the others hold rows without it.
    assert table_rows_without_header(chunks) > 0


def test_a_paragraph_in_one_long_line_is_split_between_words():
    paragraph = " ".join(f"Sentence number {i} ends here." for i in range(120))
    chunks = chunk_documents([make_doc(f"## 1 Scope\n{paragraph}")], "structure", size=800)
    assert len(chunks) > 3
    assert all(len(c.page_content) <= 800 for c in chunks)
    words = " ".join(c.page_content for c in chunks).split()
    assert words == f"## 1 Scope\n{paragraph}".split()


def test_an_unknown_strategy_is_named():
    with pytest.raises(ValueError, match="unknown chunking strategy"):
        get_splitter("semantic")


def test_table_rows_are_counted_without_header_and_cut():
    whole = Document("Electrical data\n| Parameter | Typ | Max |\n|---|---|---|\n| R | 2.6 | 3.2 |")
    headless = Document("| R at 175 °C | 4.6 |  |\n| Vth | 3.0 | 4.0 |")
    cut = Document("4.6 |  |\n| Vth | 3.0 | 4.0 |\n| Qg | 1")
    assert table_rows_without_header([whole]) == 0
    assert table_rows_cut([whole]) == 0
    assert table_rows_without_header([headless]) == 2
    assert table_rows_without_header([cut]) == 2
    assert table_rows_cut([cut]) == 2


def test_the_context_header_is_no_table_row():
    chunk = chunk_documents([make_doc("## Data\n\n" + TABLE)], "structure", with_context=True)[0]
    assert chunk.page_content.splitlines()[0].count("|") >= 2
    assert table_rows_without_header([chunk]) == 0
    assert table_rows_cut([chunk]) == 0


def test_the_corpus_chunks_as_the_notebooks_describe():
    # The numbers of steps W2.1, W3.2 and W4.2: 116 fixed chunks with overlap in W2.1, 103
    # fixed chunks of the baseline and 104 chunks by headings in which every table stands
    # whole with its header row.
    first = chunk_documents(load_documents(), "fixed", size=800, overlap=100)
    assert len(first) == 116
    naive = chunk_documents(load_documents(parser="naive"), "fixed", size=800)
    assert len(naive) == 103
    structure = chunk_documents(load_documents(), "structure", size=1000)
    assert len(structure) == 104
    assert table_rows_cut(structure) == 0
    assert table_rows_without_header(structure) == 0
