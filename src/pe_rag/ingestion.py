"""Load the corpus as LangChain documents: PDF, DOCX and Markdown files become text.

``CorpusLoader`` is a LangChain document loader. It returns one ``Document`` per file, with
the text in ``page_content`` and the manifest entries (document ID, product, revision,
validity) in ``metadata``. Two PDF parsers are offered so that walkthrough W3 can compare
them:

* ``naive``: plain text extraction with pypdf. Every table cell lands on a line of its
  own, so values lose their column, and DOCX tables are lost completely.
* ``table_aware``: pdfplumber finds tables and writes them as Markdown tables,
  in reading order with the surrounding text. DOCX tables are kept as well.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from pe_rag.config import CORPUS_DIR, COURSE_DATE, MANIFEST_PATH


def read_manifest(path: Path = MANIFEST_PATH) -> list[dict[str, str]]:
    """Read ``manifest.csv`` and skip the comment line at the top.

    Args:
        path: Location of the manifest.

    Returns:
        One dictionary per document.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    return list(csv.DictReader(lines))


def table_to_markdown(rows: list[list[Any]]) -> str:
    """Write a table (list of rows) as a Markdown table.

    Args:
        rows: Table rows. The first row is used as header.

    Returns:
        The Markdown text, or an empty string for an empty table.
    """
    clean = [
        [" ".join(str(cell or "").split()) for cell in row]
        for row in rows
        if row and any(cell for cell in row)
    ]
    if not clean:
        return ""
    width = max(len(row) for row in clean)
    clean = [row + [""] * (width - len(row)) for row in clean]
    lines = ["| " + " | ".join(clean[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(row) + " |" for row in clean[1:]]
    return "\n".join(lines)


def read_pdf_naive(path: Path) -> str:
    """Extract plain text from a PDF with pypdf (no table structure)."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_pdf_table_aware(path: Path) -> str:
    """Extract text and tables from a PDF in reading order.

    Tables found by pdfplumber are written as Markdown tables. The text above,
    between and below the tables is extracted separately, so that every table
    stays next to the heading that introduces it.
    """
    import pdfplumber

    parts: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            tables = sorted(page.find_tables(), key=lambda t: t.bbox[1])
            top = 0.0
            for table in tables:
                x0, t_top, x1, t_bottom = table.bbox
                if t_top > top:
                    above = page.crop((0, top, page.width, t_top)).extract_text()
                    parts.append(above or "")
                parts.append(table_to_markdown(table.extract()))
                top = t_bottom
            if top < page.height:
                rest = page.crop((0, top, page.width, page.height)).extract_text()
                parts.append(rest or "")
    return "\n".join(p for p in parts if p.strip())


def read_docx(path: Path, keep_tables: bool = True) -> str:
    """Read a DOCX file: headings, paragraphs and (optionally) tables in order.

    Args:
        path: The DOCX file.
        keep_tables: If False, tables are skipped, as in a naive parser.

    Returns:
        Text in Markdown style (headings start with ``#``).
    """
    from docx import Document as DocxDocument
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = DocxDocument(str(path))
    parts: list[str] = []
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, doc)
            text = paragraph.text.strip()
            if not text:
                continue
            style = paragraph.style.name if paragraph.style is not None else ""
            if style.startswith("Heading"):
                level = style.replace("Heading", "").strip() or "1"
                text = "#" * int(level) + " " + text if level.isdigit() else text
            parts.append(text)
        elif tag == "tbl" and keep_tables:
            table = Table(child, doc)
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            parts.append(table_to_markdown(rows))
    return "\n\n".join(parts)


def read_document(path: Path, fmt: str, parser: str = "table_aware") -> str:
    """Read one file with the chosen parser.

    Args:
        path: The file to read.
        fmt: ``pdf``, ``docx`` or ``md``.
        parser: ``naive`` or ``table_aware``.

    Returns:
        The extracted text.
    """
    if fmt == "pdf":
        return read_pdf_naive(path) if parser == "naive" else read_pdf_table_aware(path)
    if fmt == "docx":
        return read_docx(path, keep_tables=parser != "naive")
    return path.read_text(encoding="utf-8")


def current_revisions(rows: list[dict[str, str]], as_of: str = COURSE_DATE) -> set[str]:
    """Return the IDs of the revisions that are valid on ``as_of``.

    A revision is current if it has the latest ``valid_from`` date on or before ``as_of``
    among all revisions of the same document number.

    Args:
        rows: Rows of the manifest.
        as_of: Reference date in ISO format (YYYY-MM-DD).

    Returns:
        The document IDs of the current revisions.
    """
    latest: dict[str, str] = {}
    for row in rows:
        number = row["doc_id"].rsplit("-", 1)[0]
        if row["valid_from"] <= as_of:
            latest[number] = max(latest.get(number, ""), row["valid_from"])
    return {
        row["doc_id"]
        for row in rows
        if latest.get(row["doc_id"].rsplit("-", 1)[0]) == row["valid_from"]
    }


class CorpusLoader(BaseLoader):
    """LangChain document loader for the corpus of the course.

    Each document carries the metadata that every chunk inherits and that the filters,
    the citations and the context header use: ``doc_id``, ``doc_number``, ``title``,
    ``doc_type``, ``products``, ``revision``, ``valid_from``, ``is_current`` and ``source``.
    """

    def __init__(
        self,
        parser: str = "table_aware",
        corpus_dir: Path = CORPUS_DIR,
        as_of: str = COURSE_DATE,
    ) -> None:
        """Choose the parser and the corpus.

        Args:
            parser: ``naive`` or ``table_aware`` (see the module docstring).
            corpus_dir: Folder that contains ``manifest.csv`` and the files.
            as_of: Reference date for current and superseded revisions (YYYY-MM-DD).
        """
        self.parser = parser
        self.corpus_dir = corpus_dir
        self.as_of = as_of

    def lazy_load(self) -> Iterator[Document]:
        """Read the files of the manifest one by one, in manifest order."""
        rows = read_manifest(self.corpus_dir / "manifest.csv")
        current = current_revisions(rows, self.as_of)
        for row in rows:
            path = self.corpus_dir / row["path"]
            yield Document(
                id=row["doc_id"],
                page_content=read_document(path, row["format"], self.parser),
                metadata={
                    "doc_id": row["doc_id"],
                    "doc_number": row["doc_id"].rsplit("-", 1)[0],
                    "title": row["title"],
                    "doc_type": row["doc_type"],
                    "products": [p.strip() for p in row["product"].split(";") if p.strip()],
                    "revision": row["revision"],
                    "valid_from": row["valid_from"],
                    "is_current": row["doc_id"] in current,
                    "source": row["path"],
                },
            )


def load_documents(
    parser: str = "table_aware",
    corpus_dir: Path = CORPUS_DIR,
    as_of: str = COURSE_DATE,
) -> list[Document]:
    """Load every document of the manifest with ``CorpusLoader``.

    Args:
        parser: ``naive`` or ``table_aware`` (see the module docstring).
        corpus_dir: Folder that contains ``manifest.csv`` and the files.
        as_of: Reference date in ISO format (YYYY-MM-DD).

    Returns:
        The documents in manifest order.
    """
    return CorpusLoader(parser, corpus_dir, as_of).load()
