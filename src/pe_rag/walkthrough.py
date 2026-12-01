"""Show the source of a definition in ``src/pe_rag`` inside a walkthrough notebook.

A walkthrough moves from a result to the code that produced it. ``show_code``
prints where a function, class, method or constant is defined and its source
lines with their line numbers, so participants read the real code of the
repository without leaving the notebook. The file is parsed, not imported, so
showing code never runs it.
"""

from __future__ import annotations

import ast
from pathlib import Path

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
        name: Name of the definition; a dot reaches into a class, for example
            ``"LLMClient.chat"``.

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
