"""Load the corpus: read the manifest and turn PDF, DOCX and Markdown into text.

Two PDF parsers are offered so that walkthrough W3 can compare them:

* ``naive``: plain text extraction with pypdf. Every table cell lands on a line of its
  own, so values lose their column, and DOCX tables are lost completely.
* ``table_aware``: pdfplumber finds tables and writes them as Markdown tables,
  in reading order with the surrounding text. DOCX tables are kept as well.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pe_rag.config import CORPUS_DIR, COURSE_DATE, MANIFEST_PATH

# File extensions that ``Document.from_file`` can read, and their format names.
FILE_FORMATS = {".pdf": "pdf", ".docx": "docx", ".md": "md", ".txt": "md"}
# A document ID is cited in square brackets, so it holds letters, digits, ".", "_", "-".
_NOT_IN_AN_ID = re.compile(r"[^\w.\-]+")


@dataclass
class Document:
    """One corpus document with its metadata and extracted text."""

    doc_id: str
    title: str
    doc_type: str
    fmt: str
    products: list[str]
    revision: str
    valid_from: str
    has_table: bool
    has_figure: bool
    path: Path
    text: str = ""
    is_current: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def doc_number(self) -> str:
        """Return the document number without revision, e.g. ``PS-101``."""
        return self.doc_id.rsplit("-", 1)[0]

    def metadata(self) -> dict[str, Any]:
        """Return the metadata that every chunk of this document inherits."""
        return {
            "doc_id": self.doc_id,
            "doc_number": self.doc_number,
            "title": self.title,
            "doc_type": self.doc_type,
            "products": self.products,
            "revision": self.revision,
            "valid_from": self.valid_from,
            "is_current": self.is_current,
        }

    @classmethod
    def from_file(cls, path: Path, doc_type: str = "own") -> Document:
        """Read one of your own files into a document with neutral metadata.

        The file name without its extension becomes the title and, with spaces
        and brackets replaced by underscores, the document ID. The format
        follows the file extension (see ``FILE_FORMATS``).

        Args:
            path: The file to read.
            doc_type: A label for the kind of document, usable in filters.

        Returns:
            The document with its extracted text.

        Raises:
            ValueError: If the file extension is not supported or the file cannot be read.
        """
        fmt = FILE_FORMATS.get(path.suffix.lower())
        if fmt is None:
            raise ValueError(f"unsupported file type {path.suffix!r}: use {sorted(FILE_FORMATS)}")
        try:
            text = read_document(path, fmt)
        except Exception as exc:  # the PDF and DOCX libraries raise many kinds of errors
            raise ValueError(f"cannot read {path.name} ({type(exc).__name__})") from exc
        return cls(
            doc_id=_NOT_IN_AN_ID.sub("_", path.stem).strip("_") or "document",
            title=path.stem,
            doc_type=doc_type,
            fmt=fmt,
            products=["ALL"],
            revision="",
            valid_from="",
            has_table=False,
            has_figure=False,
            path=path,
            text=text,
        )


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
        rows: Table rows; the first row is used as header.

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


def load_documents(
    parser: str = "table_aware",
    corpus_dir: Path = CORPUS_DIR,
    as_of: str = COURSE_DATE,
) -> list[Document]:
    """Load every document of the manifest and mark superseded revisions.

    A revision is current if it has the latest ``valid_from`` date on or before
    ``as_of`` among all revisions of the same document number.

    Args:
        parser: ``naive`` or ``table_aware`` (see the module docstring).
        corpus_dir: Folder that contains ``manifest.csv`` and the files.
        as_of: Reference date in ISO format (YYYY-MM-DD).

    Returns:
        The documents in manifest order.
    """
    docs = []
    for row in read_manifest(corpus_dir / "manifest.csv"):
        path = corpus_dir / row["path"]
        docs.append(
            Document(
                doc_id=row["doc_id"],
                title=row["title"],
                doc_type=row["doc_type"],
                fmt=row["format"],
                products=[p.strip() for p in row["product"].split(";") if p.strip()],
                revision=row["revision"],
                valid_from=row["valid_from"],
                has_table=row["has_table"].lower() == "true",
                has_figure=row["has_figure"].lower() == "true",
                path=path,
                text=read_document(path, row["format"], parser),
            )
        )
    latest: dict[str, str] = {}
    for doc in docs:
        if doc.valid_from <= as_of:
            latest[doc.doc_number] = max(latest.get(doc.doc_number, ""), doc.valid_from)
    for doc in docs:
        doc.is_current = doc.valid_from == latest.get(doc.doc_number)
    return docs
