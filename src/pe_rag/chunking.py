"""Split documents into chunks with LangChain's text splitters.

A chunk is the unit that is embedded, indexed and retrieved. Its size is a trade-off:
small chunks are precise but lose context, large chunks keep context but dilute the
embedding and cost more tokens in the prompt.

The three strategies of the course are three settings of LangChain splitters:

* ``fixed``: ``CharacterTextSplitter`` with an empty separator cuts every ``size``
  characters, through words, sentences and table rows.
* ``recursive``: ``RecursiveCharacterTextSplitter`` cuts at paragraphs first, then at line
  breaks, then at spaces, so that pieces stay below ``size``.
* ``structure``: the same splitter with the headings of the documents as the first
  separator and line breaks inside tables as the last but two, so that sections start a
  chunk and every table stays whole with its header row.
"""

from __future__ import annotations

import re
from collections import Counter

from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TextSplitter,
)

# Headings: Markdown headings, numbered lines ("3.2 Process window"), 8D steps ("D4 Root cause").
_HEADING_LINE = (
    r"(?:#{1,3} [^\n]+|(?:D[1-8](?: (?:to|and) D[1-8])?|\d+(?:\.\d+)*\.?) [A-Z][^|\n]{2,80})"
)
HEADING = re.compile(rf"^{_HEADING_LINE}$", re.MULTILINE)

# The separators of the structure strategy, from coarse to fine. The splitter cuts at the
# first one that leaves pieces below the chunk size and joins small pieces again.
STRUCTURE_SEPARATORS = [
    rf"\n(?={_HEADING_LINE}(?:\n|$))",  # before a heading line
    r"\n\n",  # between paragraphs
    r"\n(?!\|)",  # at a line break that does not start a table row
    r"\n",  # between two table rows, only for a table longer than a chunk
    " ",
    "",
]


def get_splitter(strategy: str = "structure", size: int = 1000, overlap: int = 0) -> TextSplitter:
    """Return the LangChain splitter of one chunking strategy.

    Args:
        strategy: ``fixed``, ``recursive`` or ``structure`` (see the module docstring).
        size: Maximum chunk length in characters.
        overlap: Characters of the previous chunk repeated at the start of the next one.

    Returns:
        The splitter. Its ``split_documents`` keeps the metadata of each document.
    """
    if strategy == "fixed":
        return CharacterTextSplitter(
            separator="", chunk_size=size, chunk_overlap=overlap, add_start_index=True
        )
    if strategy == "recursive":
        return RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=overlap, add_start_index=True
        )
    if strategy == "structure":
        return RecursiveCharacterTextSplitter(
            separators=STRUCTURE_SEPARATORS,
            is_separator_regex=True,
            keep_separator="start",  # a heading stays at the start of its section
            chunk_size=size,
            chunk_overlap=overlap,
            add_start_index=True,
        )
    raise ValueError(f"unknown chunking strategy: {strategy}")


def find_headings(text: str) -> list[str]:
    """Return the heading lines of a text, the places where the structure strategy cuts first."""
    return [match.group(0).lstrip("# ").strip() for match in HEADING.finditer(text)]


def number_chunks(chunks: list[Document], documents: list[Document]) -> list[Document]:
    """Give every chunk an ID such as ``DS-002-B#3`` and the heading of its section.

    Args:
        chunks: The chunks of ``split_documents``, in document order.
        documents: The documents the chunks come from, to find the headings.

    Returns:
        The chunks with ``chunk_id`` and ``heading`` in their metadata.
    """
    texts = {doc.metadata["doc_id"]: doc.page_content for doc in documents}
    counts: Counter[str] = Counter()
    for chunk in chunks:
        doc_id = chunk.metadata["doc_id"]
        chunk.id = chunk.metadata["chunk_id"] = f"{doc_id}#{counts[doc_id]}"
        counts[doc_id] += 1
        start = chunk.metadata.get("start_index", -1)
        before = [m for m in HEADING.finditer(texts.get(doc_id, "")) if m.start() <= start]
        chunk.metadata["heading"] = before[-1].group(0).lstrip("# ").strip() if before else ""
    return chunks


def add_context_header(chunk: Document) -> Document:
    """Prefix a chunk with its document context (a "context-enriched chunk").

    The header names the document, product, revision and validity, so that a chunk such
    as a bare table row still says which module and revision it belongs to. This helps
    both the embedding and the lexical index.

    Args:
        chunk: The chunk to enrich.

    Returns:
        A new chunk with the header in front of the text and the same metadata.
    """
    m = chunk.metadata
    status = "current" if m.get("is_current") else "superseded"
    revision = f"Rev {m['revision']} " if m.get("revision") else ""
    valid = f", valid from {m['valid_from']}" if m.get("valid_from") else ""
    header = (
        f"[{m['doc_id']}] {m['title']} | {m['doc_type']} | product: "
        f"{', '.join(m['products'])} | {revision}({status}{valid})"
    )
    return Document(id=chunk.id, page_content=f"{header}\n{chunk.page_content}", metadata=m)


def chunk_documents(
    docs: list[Document],
    strategy: str = "structure",
    size: int = 1000,
    overlap: int = 0,
    with_context: bool = False,
) -> list[Document]:
    """Chunk all documents with one strategy.

    Args:
        docs: Documents from ``load_documents``.
        strategy: ``fixed``, ``recursive`` or ``structure``.
        size: Maximum chunk length in characters.
        overlap: Overlap in characters.
        with_context: Add the document context header to every chunk.

    Returns:
        All chunks of all documents, each with ``chunk_id`` and ``heading`` in its metadata.
    """
    chunks = number_chunks(get_splitter(strategy, size, overlap).split_documents(docs), docs)
    return [add_context_header(c) for c in chunks] if with_context else chunks


# The rule line below the header row of a Markdown table, such as "|---|---|".
_TABLE_RULE = re.compile(r"^\|\s*:?-{3,}")


def _table_lines(chunk: Document) -> tuple[list[str], bool]:
    """The stripped lines of a chunk that touch a table edge, and whether it holds a rule line.

    A table line starts or ends with "|". The context header has bars only between its
    fields, so it is no table line.
    """
    lines = [line.strip() for line in chunk.page_content.splitlines()]
    table = [line for line in lines if line.startswith("|") or line.endswith("|")]
    return table, any(_TABLE_RULE.match(line) for line in table)


def table_rows_without_header(chunks: list[Document]) -> int:
    """Count the table rows that sit in a chunk without the header row of their table.

    Such a row keeps its values, but nothing in its chunk says which column a value
    belongs to, so a typical and a maximum value look the same.
    """
    count = 0
    for chunk in chunks:
        table, has_rule = _table_lines(chunk)
        if not has_rule:
            count += sum(1 for line in table if line.startswith("|"))
    return count


def table_rows_cut(chunks: list[Document]) -> int:
    """Count the table rows that a chunk boundary cuts, so that a chunk holds only part of them.

    A cut row starts with "|" and stops before its last cell, or it begins in the middle
    of a row and ends with "|".
    """
    count = 0
    for chunk in chunks:
        table, _ = _table_lines(chunk)
        count += sum(1 for line in table if line.startswith("|") != line.endswith("|"))
    return count
