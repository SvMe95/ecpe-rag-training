"""Split documents into chunks: fixed-size, recursive and structure-aware.

A chunk is the unit that is embedded, indexed and retrieved. Its size is a
trade-off: small chunks are precise but lose context, large chunks keep
context but dilute the embedding and cost more tokens in the prompt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pe_rag.ingestion import Document

# A heading is a Markdown heading or a numbered line such as "3.2 Process window".
_HEADING = re.compile(
    r"^(#{1,3} .+|(?:D[1-8](?: (?:to|and) D[1-8])?|\d+(?:\.\d+)*\.?) [A-Z][^|\n]{2,80})$",
    re.MULTILINE,
)


@dataclass
class Chunk:
    """A piece of a document plus the metadata needed for filtering and citing."""

    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def fixed_size_chunks(doc: Document, size: int = 800, overlap: int = 0) -> list[Chunk]:
    """Cut the text every ``size`` characters, ignoring sentences and tables.

    Args:
        doc: The document to split.
        size: Chunk length in characters.
        overlap: Characters repeated at the start of the next chunk.

    Returns:
        The chunks in document order.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    step = size - overlap
    pieces = [doc.text[i : i + size] for i in range(0, max(1, len(doc.text)), step)]
    return _to_chunks(doc, [p for p in pieces if p.strip()])


def recursive_chunks(
    doc: Document,
    size: int = 800,
    overlap: int = 100,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
) -> list[Chunk]:
    """Split at the coarsest separator that keeps pieces below ``size``.

    Args:
        doc: The document to split.
        size: Maximum chunk length in characters.
        overlap: Characters of the previous chunk repeated at the start.
        separators: Separators from coarse (paragraph) to fine (word).

    Returns:
        The chunks in document order.
    """
    pieces = _split_recursive(doc.text, size, separators)
    if overlap > 0:
        pieces = [
            (pieces[i - 1][-overlap:] + " " if i > 0 else "") + piece
            for i, piece in enumerate(pieces)
        ]
    return _to_chunks(doc, pieces)


def _split_recursive(text: str, size: int, separators: tuple[str, ...]) -> list[str]:
    if len(text) <= size or not separators:
        return [text] if text.strip() else []
    sep, finer = separators[0], separators[1:]
    pieces: list[str] = []
    current = ""
    for part in text.split(sep):
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= size:
            current = candidate
            continue
        if current.strip():
            pieces.append(current)
        if len(part) > size:
            pieces.extend(_split_recursive(part, size, finer))
            current = ""
        else:
            current = part
    if current.strip():
        pieces.append(current)
    return pieces


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split text into (heading, body) sections at heading lines."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [("", text)]
    sections = []
    if matches[0].start() > 0 and text[: matches[0].start()].strip():
        sections.append(("", text[: matches[0].start()]))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((match.group(0).lstrip("# ").strip(), text[match.end() : end]))
    return sections


def structure_aware_chunks(doc: Document, max_chars: int = 1200) -> list[Chunk]:
    """Split at headings, keep Markdown tables whole and merge small sections.

    Whole sections are added to the current chunk while it stays within
    ``max_chars``, so that short neighbouring sections such as "Scope" and
    "Purpose" share one chunk. A section that is too long on its own is split
    at line breaks, but never inside a table.

    Args:
        doc: The document to split (best with the table-aware parser).
        max_chars: Target maximum length of a chunk in characters.

    Returns:
        The chunks in document order; each records its first section heading.
    """
    chunks: list[Chunk] = []
    current, heading = "", ""
    for section_heading, body in split_sections(doc.text):
        blocks = _blocks_keeping_tables(body)
        if section_heading:
            blocks = [section_heading, *blocks]
        section_length = sum(len(block) + 1 for block in blocks)
        if current and len(current) + section_length > max_chars:
            # Start the section in a new chunk instead of splitting it.
            chunks.append(_make_chunk(doc, len(chunks), current, heading))
            current = ""
        for block in blocks:
            if current and len(current) + len(block) + 1 > max_chars:
                chunks.append(_make_chunk(doc, len(chunks), current, heading))
                current = ""
            if not current:
                heading = section_heading
            current = f"{current}\n{block}" if current else block
    if current.strip():
        chunks.append(_make_chunk(doc, len(chunks), current, heading))
    return chunks


def _blocks_keeping_tables(body: str) -> list[str]:
    """Group consecutive table lines into one block; other lines stay single."""
    blocks: list[str] = []
    table: list[str] = []
    for line in body.splitlines():
        if line.strip().startswith("|"):
            table.append(line)
            continue
        if table:
            blocks.append("\n".join(table))
            table = []
        if line.strip():
            blocks.append(line)
    if table:
        blocks.append("\n".join(table))
    return blocks


def _make_chunk(doc: Document, index: int, text: str, heading: str) -> Chunk:
    """Build a chunk; the heading is added only if the text does not start with it."""
    metadata = doc.metadata() | {"heading": heading}
    body = text.strip()
    first_line = body.split("\n", 1)[0].strip()
    if heading and first_line != heading.strip():
        body = f"{heading}\n{body}"
    return Chunk(f"{doc.doc_id}#{index}", doc.doc_id, body, metadata)


def _to_chunks(doc: Document, pieces: list[str]) -> list[Chunk]:
    return [
        Chunk(f"{doc.doc_id}#{i}", doc.doc_id, piece.strip(), doc.metadata() | {"heading": ""})
        for i, piece in enumerate(pieces)
    ]


def add_context_header(chunk: Chunk) -> Chunk:
    """Prefix a chunk with its document context (a "context-enriched chunk").

    The header names the document, product, revision and validity, so that a
    chunk such as a bare table row still says which module and revision it
    belongs to. This helps both the embedding and the lexical index.

    Args:
        chunk: The chunk to enrich.

    Returns:
        A new chunk with the header in front of the text.
    """
    m = chunk.metadata
    status = "current" if m.get("is_current") else "superseded"
    revision = f"Rev {m['revision']} " if m.get("revision") else ""
    valid = f", valid from {m['valid_from']}" if m.get("valid_from") else ""
    header = (
        f"[{m['doc_id']}] {m['title']} | {m['doc_type']} | product: "
        f"{', '.join(m['products'])} | {revision}({status}{valid})"
    )
    return Chunk(chunk.chunk_id, chunk.doc_id, f"{header}\n{chunk.text}", chunk.metadata)


def chunk_documents(
    docs: list[Document],
    strategy: str = "structure",
    size: int = 800,
    overlap: int = 100,
    with_context: bool = False,
) -> list[Chunk]:
    """Chunk all documents with one strategy.

    Args:
        docs: Documents from ``load_documents``.
        strategy: ``fixed``, ``recursive`` or ``structure``.
        size: Chunk size in characters (maximum size for ``structure``).
        overlap: Overlap in characters (ignored by ``structure``).
        with_context: Add the document context header to every chunk.

    Returns:
        All chunks of all documents.
    """
    chunks: list[Chunk] = []
    for doc in docs:
        if strategy == "fixed":
            chunks += fixed_size_chunks(doc, size, overlap)
        elif strategy == "recursive":
            chunks += recursive_chunks(doc, size, overlap)
        elif strategy == "structure":
            chunks += structure_aware_chunks(doc, size)
        else:
            raise ValueError(f"unknown chunking strategy: {strategy}")
    return [add_context_header(c) for c in chunks] if with_context else chunks
