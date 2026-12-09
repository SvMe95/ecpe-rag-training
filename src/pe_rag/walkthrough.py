"""Show the source of a definition in ``src/pe_rag`` inside a walkthrough notebook.

A walkthrough moves from a result to the code that produced it. ``show_code``
prints where a function, class, method or constant is defined and its source
lines with their line numbers, so participants read the real code of the
repository without leaving the notebook. The file is parsed, not imported, so
showing code never runs it.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.documents import Document
    from langchain_core.language_models import BaseChatModel

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]


def _defines(node: ast.stmt, name: str) -> bool:
    """Return True if the statement defines ``name`` (function, class or assignment)."""
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return node.name == name
    if isinstance(node, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id == name
    return False


def locate(module: str, name: str) -> tuple[Path, int, int]:
    """Find a definition in ``src/pe_rag/<module>.py``.

    Args:
        module: Module name inside the package, for example ``"llm"``.
        name: Name of the definition. A dot reaches into a class, for example
            ``"BM25Index.score"``.

    Returns:
        The file, the first line (decorators included) and the last line.

    Raises:
        LookupError: If the module has no such definition.
    """
    path = PACKAGE_DIR / f"{module}.py"
    if not path.exists():
        raise LookupError(f"there is no module src/pe_rag/{module}.py")
    body = ast.parse(path.read_text(encoding="utf-8")).body
    node: ast.stmt | None = None
    for part in name.split("."):
        node = next((n for n in body if _defines(n, part)), None)
        if node is None:
            raise LookupError(f"{name} is not defined in src/pe_rag/{module}.py")
        body = getattr(node, "body", [])
    assert node is not None and node.end_lineno is not None
    decorators = getattr(node, "decorator_list", [])
    first = min([node.lineno, *(d.lineno for d in decorators)])
    return path, first, node.end_lineno


def show_code(module: str, name: str, max_lines: int = 40) -> None:
    """Print the file, the line numbers and the source of a definition.

    Args:
        module: Module name inside the package, for example ``"generation"``.
        name: Function, class, method (``"Class.method"``) or constant.
        max_lines: Longer definitions are cut after this many lines, with a note
            that names the line where the rest can be read in the file.
    """
    path, first, last = locate(module, name)
    lines = path.read_text(encoding="utf-8").splitlines()[first - 1 : last]
    where = path.relative_to(PROJECT_ROOT).as_posix()
    print(f"{where}, lines {first} to {last}: {name}")
    print()
    for number, line in enumerate(lines[:max_lines], start=first):
        print(f"{number:4} | {line}")
    if len(lines) > max_lines:
        rest = len(lines) - max_lines
        print(f"     | ({rest} more lines: open {where} at line {first + max_lines})")


# Small helpers of the walkthrough cells. They live here so that a cell shows only the step
# itself, as on day 1 of the course, where helper functions sit outside the notebook
# (decision 183). Each one is short enough to read with ``show_code``.


def ask_repeatedly(
    model: BaseChatModel, question: str, temperature: float, times: int = 3
) -> list[str]:
    """Ask the same question several times and return the answers (step W1.2).

    ``batch`` sends the requests at the same time, each with the same question.

    Args:
        model: The chat model.
        question: The question, sent alone as a user message.
        temperature: The temperature of every request.
        times: How often the question is asked.

    Returns:
        The answers in the order of the requests, without surrounding spaces.
    """
    replies = model.bind(temperature=temperature).batch([question] * times)
    return [reply.text.strip() for reply in replies]


def next_token_probabilities(model: BaseChatModel, question: str, top: int = 5) -> dict[str, float]:
    """Return the most likely first tokens of the answer with their probabilities (step W1.2).

    One request asks the API for the log probabilities of the first token.

    Args:
        model: The chat model.
        question: The question, sent alone as a user message.
        top: How many tokens to return. OpenAI returns at most 5.

    Returns:
        Token -> probability, the most likely first. Empty if the endpoint returns none.
    """
    reply = model.bind(logprobs=True, top_logprobs=top, max_tokens=5).invoke(question)
    first = ((reply.response_metadata.get("logprobs") or {}).get("content") or [{}])[0]
    return {e["token"]: math.exp(e["logprob"]) for e in first.get("top_logprobs") or []}


def with_temperature(probabilities: Mapping[str, float], temperature: float) -> dict[str, float]:
    """Rescale token probabilities to another temperature and make them sum to 1 (step W1.2).

    The model divides its scores by the temperature before the softmax, which raises each
    probability to the power 1 / temperature. Temperature 0 keeps only the most likely token.

    Args:
        probabilities: Token -> probability at temperature 1, as the API returns them.
        temperature: The new temperature, 0 or more.

    Returns:
        Token -> probability at the new temperature, in the same order.
    """
    if not probabilities:
        return {}
    if temperature <= 0:
        best = max(probabilities, key=lambda token: probabilities[token])
        return {token: float(token == best) for token in probabilities}
    weights = {token: p ** (1 / temperature) for token, p in probabilities.items()}
    total = sum(weights.values())
    return {token: weight / total for token, weight in weights.items()}


def line_with(text: str, word: str) -> str:
    """Return the first line of a text that contains a word, or else its first line (step W2.3).

    The data notice that opens every synthetic document is skipped, so that the line says
    something about the content.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines:
        if word.lower() in line.lower():
            return line
    content = [line for line in lines if "Fictional training data" not in line]
    return (content or lines)[0]


SECTION_WIDTH = 72


def section(title: str = "") -> None:
    """Print a separator line, with a short title if given, between blocks of one output."""
    if not title:
        print("-" * SECTION_WIDTH)
        return
    head = f"---- {title} "
    print(head + "-" * max(4, SECTION_WIDTH - len(head)))


def show_lines(text: str, first: str, count: int) -> None:
    """Print ``count`` lines of a text, from the first line that contains ``first`` (step W3.1)."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if first in line)
    for line in lines[start : start + count]:
        print("   ", line.strip())


def show_hits(documents: list[Document]) -> None:
    """Print document, revision, validity and products of each chunk (step W3.3)."""
    for doc in documents:
        m = doc.metadata
        print(
            f"    {m['doc_id']:10} Rev {m['revision']}  current: {m['is_current']}  "
            f"products: {m['products']}"
        )


def answer_chunk(
    documents: list[Document], doc_id: str, value: str, unit: str
) -> tuple[int, Document] | None:
    """Find the first chunk of one document that holds a value with its unit (step W3.5).

    Args:
        documents: A ranking of chunks, the best first.
        doc_id: The document that answers the question, for example ``"DS-002-B"``.
        value: The value of the reference answer, for example ``"4.6"``.
        unit: Its unit, for example ``"mΩ"``.

    Returns:
        Rank and chunk, with the first chunk on rank 1, or None if no chunk holds the value.
    """
    from pe_rag.evaluation import value_in_row

    for rank, doc in enumerate(documents, start=1):
        if doc.metadata["doc_id"] == doc_id and value_in_row(value, unit, doc.page_content):
            return rank, doc
    return None


def show_top(documents: list[Document], values: tuple[str, ...], unit: str, top: int = 5) -> None:
    """Print the first chunks of a ranking and which of some values each one holds (step W3.5).

    Args:
        documents: A ranking of chunks, the best first.
        values: Values to look for in each chunk, for example the old and the new one.
        unit: The unit of these values.
        top: How many chunks to print.
    """
    from pe_rag.evaluation import value_in_row

    for doc in documents[:top]:
        m = doc.metadata
        status = "current" if m["is_current"] else "superseded"
        held = [v for v in values if value_in_row(v, unit, doc.page_content)]
        shown = f"{held[0]} {unit}" if held else ""
        print(f"    {m['doc_id']:10} Rev {m['revision']}  {status:10} {shown}")


def sentences_with(doc_id: str, *phrases: str) -> list[str]:
    """Return the sentences of one corpus document that hold one of some phrases (step W5.5).

    Args:
        doc_id: The document, for example ``"8D-302-A"``.
        *phrases: A sentence counts if it contains one of these texts.

    Returns:
        The sentences in the order of the document, each on one line.
    """
    from pe_rag.ingestion import load_documents

    text = next(doc.page_content for doc in load_documents() if doc.metadata["doc_id"] == doc_id)
    sentences = re.split(r"(?<=\.)\s+", " ".join(text.split()))
    return [sentence for sentence in sentences if any(phrase in sentence for phrase in phrases)]


def table_picture(path: Path, caption: str, resolution: int = 110) -> object:
    """Return a picture of the table under a caption, as a PDF viewer shows it (step W3.1).

    Args:
        path: The PDF file.
        caption: The start of the caption above the table, for example ``"Table 2"``.
        resolution: Dots per inch of the picture.

    Returns:
        The picture of the caption and the table below it, which a notebook displays.
    """
    import pdfplumber  # imported here, because only the notebooks draw pictures

    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            found = page.search(caption)
            if not found:
                continue
            top = found[0]["top"] - 6
            tables = [t for t in page.find_tables() if t.bbox[1] > top]
            if not tables:
                continue
            x0, _, x1, bottom = min(tables, key=lambda t: t.bbox[1]).bbox
            box = (max(0, x0 - 8), max(0, top), min(page.width, x1 + 8), bottom + 6)
            return page.crop(box).to_image(resolution=resolution)
    raise LookupError(f"No table under {caption!r} in {path.name}")


def translate_questions(
    model: BaseChatModel, questions: list[str], language: str = "German"
) -> list[str]:
    """Translate questions in one request, as engineers would ask them (step W3.7).

    Args:
        model: The chat model.
        questions: The questions, in English.
        language: The language to translate into.

    Returns:
        The translated questions in the same order.
    """
    import json

    from langchain_core.prompts import ChatPromptTemplate

    from pe_rag.llm import json_schema

    instruction = (
        f"Translate each question into {language} as an engineer at a plant would ask it. "
        "Keep product names, document IDs, lot IDs, symbols and numbers as they are. "
        "Return the questions in the same order."
    )
    schema = json_schema(
        "translations", {"questions": {"type": "array", "items": {"type": "string"}}}
    )
    prompt = ChatPromptTemplate.from_messages([("system", instruction), ("human", "{questions}")])
    chain = prompt | model.with_structured_output(schema, method="json_schema", strict=True)
    translated = chain.invoke({"questions": json.dumps(questions, ensure_ascii=False)})["questions"]
    if len(translated) != len(questions):
        raise ValueError(f"{len(translated)} translations for {len(questions)} questions")
    return translated
