"""The four agent tools and their JSON schemas.

Every tool is a plain Python function plus a JSON schema that tells the model
what the tool does and which arguments it takes:

* ``search_documents``: the RAG pipeline as a tool.
* ``get_lot_test_results``: a read-only lookup in ``data/production.sqlite``.
* ``estimate_junction_temperature``: a steady-state estimate from loss power
  and the thermal resistance chain.
* ``draft_quality_ticket``: returns a draft only, after explicit human
  confirmation; it writes nothing.

The model only proposes calls. ``pe_rag.agent`` decides whether a call runs.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pe_rag.config import DB_PATH

LOT_ID_PATTERN = re.compile(r"L\d{4}-\d{3}")
FILTER_KEYS = ("product", "doc_type", "revision", "current_only", "doc_number")
SEVERITIES = ("minor", "major", "critical")
DATA_NOTICE = "Fictional training data - not for engineering use"

_pipeline: Any = None


def set_pipeline(pipeline: Any) -> None:
    """Let ``search_documents`` use a pipeline that is already built.

    Building the index takes a few seconds; a notebook that already has a
    pipeline passes it here instead of building a second one.
    """
    global _pipeline
    _pipeline = pipeline


def get_pipeline() -> Any:
    """Return the shared pipeline and build the improved configuration on first use."""
    global _pipeline
    if _pipeline is None:
        # Imported here because indexing is slow and not every tool needs it.
        from pe_rag.pipeline import IMPROVED, RagPipeline

        _pipeline = RagPipeline(IMPROVED)
    return _pipeline


def search_documents(
    query: str, filters: dict[str, Any] | None = None, k: int = 5
) -> dict[str, Any]:
    """Search the document corpus with the improved retrieval pipeline.

    Args:
        query: What to look for, in natural language.
        filters: Optional metadata filters (``product``, ``doc_type``,
            ``revision``, ``current_only``, ``doc_number``). Filters inferred
            from the query are kept unless overridden, so that only current
            revisions are searched by default.
        k: Number of passages to return (1 to 10).

    Returns:
        The query, the filters used and the passages with document ID, title,
        revision and text.

    Raises:
        ValueError: If a filter key is unknown.
    """
    from pe_rag.retrieval import infer_filters

    unknown = sorted(set(filters or {}) - set(FILTER_KEYS))
    if unknown:
        raise ValueError(f"unknown filter keys {unknown}; allowed: {', '.join(FILTER_KEYS)}")
    combined = infer_filters(query) | dict(filters or {})
    if "revision" in combined:
        # A named revision may be a superseded one, so the current-only rule is lifted.
        combined.pop("current_only", None)
    hits = get_pipeline().retrieve(query, k=max(1, min(int(k), 10)), filters=combined)
    results = [
        {
            "doc_id": hit.chunk.doc_id,
            "title": hit.chunk.metadata["title"],
            "revision": hit.chunk.metadata["revision"],
            "is_current": hit.chunk.metadata["is_current"],
            "score": round(float(hit.score), 4),
            "text": hit.chunk.text[:1200],
        }
        for hit in hits
    ]
    return {"query": query, "filters": combined, "results": results}


def _connect_read_only() -> sqlite3.Connection:
    """Open the production database read-only.

    ``mode=ro`` makes SQLite refuse every write, so a wrong or manipulated tool
    call cannot change production data.
    """
    uri = DB_PATH.resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


def get_lot_test_results(lot_id: str) -> dict[str, Any]:
    """Look up a production lot and its end-of-line test results (read-only).

    Args:
        lot_id: Lot number of the form ``L<yymm>-<nnn>``, e.g. ``L2607-031``.

    Returns:
        Lot data, results per test step, yield and linked deviations, or
        ``found: False`` if the lot does not exist. ``worst_value`` is the
        worst single measurement of a step; it lies beyond ``limit_value``
        whenever ``failed`` is above zero.

    Raises:
        ValueError: If ``lot_id`` does not have the expected form.
    """
    lot_id = lot_id.strip().upper()
    if not LOT_ID_PATTERN.fullmatch(lot_id):
        raise ValueError(f"lot_id {lot_id!r} does not have the form L2607-031")
    con = _connect_read_only()
    try:
        lot = con.execute("SELECT * FROM lots WHERE lot_id = ?", (lot_id,)).fetchone()
        if lot is None:
            return {
                "lot_id": lot_id,
                "found": False,
                "message": "No lot with this ID in the production database.",
                "data_notice": DATA_NOTICE,
            }
        tests = [
            dict(row)
            for row in con.execute(
                "SELECT test_step, test_date, tester, tested, failed, limit_value, "
                "worst_value, unit FROM eol_results WHERE lot_id = ? ORDER BY step_order",
                (lot_id,),
            )
        ]
        deviations = [
            dict(row)
            for row in con.execute(
                "SELECT deviation_id, opened, category, description, report_id, status "
                "FROM deviations WHERE lot_id = ? ORDER BY opened",
                (lot_id,),
            )
        ]
    finally:
        con.close()
    tested = tests[0]["tested"] if tests else 0
    failed = sum(t["failed"] for t in tests)
    return {
        "lot_id": lot_id,
        "found": True,
        "lot": dict(lot),
        "tested": tested,
        "failed": failed,
        "yield_percent": round(100 * (tested - failed) / tested, 1) if tested else None,
        "failures_by_test": {t["test_step"]: t["failed"] for t in tests if t["failed"]},
        "test_results": tests,
        "deviations": deviations,
        "data_notice": DATA_NOTICE,
    }


def estimate_junction_temperature(
    power_loss_w: float,
    t_coolant_c: float,
    rth_jc_k_per_w: float,
    rth_ch_k_per_w: float = 0.0,
    rth_hf_k_per_w: float = 0.0,
    tj_max_c: float = 175.0,
    design_margin_k: float = 25.0,
) -> dict[str, Any]:
    """Estimate the steady-state junction temperature of one switch.

    The losses flow through the thermal resistances in series, so

    ``Tj = T_coolant + P_loss * (Rth(j-c) + Rth(c-h) + Rth(h-f))``.

    For a directly cooled pin-fin module, pass ``Rth(j-f)`` as
    ``rth_jc_k_per_w`` and leave the other two at zero.

    Args:
        power_loss_w: Total loss power of the switch in W.
        t_coolant_c: Coolant (or ambient) temperature in °C.
        rth_jc_k_per_w: Junction-to-case thermal resistance in K/W.
        rth_ch_k_per_w: Case-to-heatsink resistance (thermal interface) in K/W.
        rth_hf_k_per_w: Heatsink-to-fluid (coolant) resistance in K/W.
        tj_max_c: Maximum junction temperature from the datasheet in °C.
        design_margin_k: Margin below ``tj_max_c`` required by the design rule.

    Returns:
        The estimate, the margin to the limit and the assumptions behind it.

    Raises:
        ValueError: If a power or a thermal resistance is negative.
    """
    rth = [rth_jc_k_per_w, rth_ch_k_per_w, rth_hf_k_per_w]
    if power_loss_w < 0 or any(r < 0 for r in rth):
        raise ValueError("loss power and thermal resistances must not be negative")
    rth_total = sum(rth)
    delta_t = power_loss_w * rth_total
    tj = t_coolant_c + delta_t
    design_limit = tj_max_c - design_margin_k
    return {
        "tj_c": round(tj, 1),
        "delta_t_k": round(delta_t, 1),
        "rth_total_k_per_w": round(rth_total, 4),
        "tj_max_c": tj_max_c,
        "margin_to_tj_max_k": round(tj_max_c - tj, 1),
        "design_limit_c": design_limit,
        "within_design_margin": tj <= design_limit,
        "assumptions": [
            "steady state: constant losses, no transient thermal impedance",
            "one switch; heat coupling between switches is neglected",
            "thermal resistances taken from the datasheet at nominal flow",
        ],
    }


def draft_quality_ticket(
    title: str,
    description: str,
    lot_id: str = "",
    product: str = "",
    severity: str = "minor",
    references: list[str] | None = None,
    *,
    human_confirmed: bool = False,
) -> dict[str, Any]:
    """Return a draft quality ticket; needs human confirmation and writes nothing.

    The model never sees ``human_confirmed``: the agent sets it only after a
    person approved the call. Calling the function without confirmation
    raises an error, so the rule holds even if the agent code has a bug.

    Args:
        title: Short title of the ticket.
        description: What was observed and why a ticket is needed.
        lot_id: Affected lot, if any.
        product: Affected product, if any.
        severity: ``minor``, ``major`` or ``critical``.
        references: Document IDs that support the ticket.
        human_confirmed: Set by the agent after a person approved the call.

    Returns:
        The draft. Nothing is stored or sent anywhere.

    Raises:
        PermissionError: If no person confirmed the call.
        ValueError: If the severity or the lot ID is invalid.
    """
    if not human_confirmed:
        raise PermissionError("draft_quality_ticket needs explicit human confirmation")
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {', '.join(SEVERITIES)}")
    if lot_id and not LOT_ID_PATTERN.fullmatch(lot_id):
        raise ValueError(f"lot_id {lot_id!r} does not have the form L2607-031")
    digest = hashlib.sha1(f"{title}|{lot_id}|{description}".encode()).hexdigest()[:6]
    return {
        "status": "draft",
        "written": False,
        "draft": {
            "draft_id": f"DRAFT-{digest.upper()}",
            "title": title,
            "description": description,
            "lot_id": lot_id,
            "product": product,
            "severity": severity,
            "references": list(references or []),
        },
        "next_step": "A quality engineer reviews the draft and enters it in the quality system.",
        "data_notice": DATA_NOTICE,
    }


@dataclass(frozen=True)
class ToolSpec:
    """A tool: the function, its JSON schema and whether a person must confirm it."""

    name: str
    function: Callable[..., dict[str, Any]]
    description: str
    parameters: dict[str, Any]
    requires_confirmation: bool = False

    def schema(self) -> dict[str, Any]:
        """Return the tool definition in the Chat Completions format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _number(description: str) -> dict[str, str]:
    """Return the schema of a number parameter; the description tells the model the unit."""
    return {"type": "number", "description": description}


TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in [
        ToolSpec(
            "search_documents",
            search_documents,
            "Search datasheets, specifications, work instructions, reports and "
            "agreements of Varnholt Power Modules. Returns passages with document IDs.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for."},
                    "filters": {
                        "type": "object",
                        "description": "Optional metadata filters.",
                        "properties": {
                            "product": {"type": "string", "enum": ["SH750", "SH1200", "IH1200"]},
                            "doc_type": {"type": "string"},
                            "revision": {"type": "string"},
                            "current_only": {"type": "boolean"},
                            "doc_number": {"type": "string"},
                        },
                        "additionalProperties": False,
                    },
                    "k": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            "get_lot_test_results",
            get_lot_test_results,
            "Read end-of-line test results, yield and deviations of one production lot. "
            "Per test step, worst_value is the worst single measurement; it lies beyond "
            "limit_value when failed is above zero.",
            {
                "type": "object",
                "properties": {"lot_id": {"type": "string", "pattern": r"^L\d{4}-\d{3}$"}},
                "required": ["lot_id"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            "estimate_junction_temperature",
            estimate_junction_temperature,
            "Steady-state junction temperature from loss power, coolant temperature "
            "and the thermal resistance chain. Use it instead of mental arithmetic.",
            {
                "type": "object",
                "properties": {
                    "power_loss_w": _number("Total loss power of one switch in W."),
                    "t_coolant_c": _number("Coolant or ambient temperature in °C."),
                    "rth_jc_k_per_w": _number(
                        "Junction-to-case resistance Rth(j-c) in K/W. For a directly cooled "
                        "pin-fin module, pass Rth(j-f) from the datasheet here and leave the "
                        "other two resistances at zero."
                    ),
                    "rth_ch_k_per_w": _number("Case-to-heatsink resistance Rth(c-h) in K/W."),
                    "rth_hf_k_per_w": _number("Heatsink-to-coolant resistance Rth(h-f) in K/W."),
                    "tj_max_c": _number("Maximum junction temperature from the datasheet in °C."),
                    "design_margin_k": _number("Required margin below tj_max_c in K."),
                },
                "required": ["power_loss_w", "t_coolant_c", "rth_jc_k_per_w"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            "draft_quality_ticket",
            draft_quality_ticket,
            "Prepare a draft quality ticket. A person must approve the call; "
            "the draft is not stored or sent.",
            {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "lot_id": {"type": "string"},
                    "product": {"type": "string"},
                    "severity": {"type": "string", "enum": list(SEVERITIES)},
                    "references": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "description"],
                "additionalProperties": False,
            },
            requires_confirmation=True,
        ),
    ]
}


def tool_schemas(names: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Return the Chat Completions definitions of the named tools (default: all)."""
    return [TOOLS[name].schema() for name in (names or TOOLS)]


# A fifth tool for step W6.3, built on the pattern of the four above. It is not one of the
# four built-in tools: it joins TOOLS only when register_deviations_tool() is called, so the
# agents of walkthrough W5 keep their four tools.
def get_deviations(lot_id: str) -> dict[str, Any]:
    """List the deviations recorded for one production lot (read-only).

    The pattern of ``get_lot_test_results``: the lot ID is checked before the database is
    opened, the connection is read-only, and the query takes the lot ID as a parameter
    instead of pasting it into the SQL text, so no argument can change the query.

    Args:
        lot_id: Lot number of the form ``L<yymm>-<nnn>``, e.g. ``L2604-022``.

    Returns:
        The lot ID and its deviations, oldest first; the list is empty for a lot without
        deviations.

    Raises:
        ValueError: If ``lot_id`` does not have the expected form.
    """
    if not LOT_ID_PATTERN.fullmatch(lot_id):
        raise ValueError(f"lot_id {lot_id!r} does not have the form L2607-031")
    con = _connect_read_only()
    try:
        rows = con.execute(
            "SELECT * FROM deviations WHERE lot_id = ? ORDER BY opened", (lot_id,)
        ).fetchall()
    finally:
        con.close()
    return {"lot_id": lot_id, "deviations": [dict(row) for row in rows]}


def count_deviations() -> int:
    """Return how many deviations the production database holds for all lots (read-only)."""
    con = _connect_read_only()
    try:
        return con.execute("SELECT COUNT(*) FROM deviations").fetchone()[0]
    finally:
        con.close()


def register_deviations_tool() -> ToolSpec:
    """Offer ``get_deviations`` to the agent as a fifth tool.

    A tool is the function plus what the model reads about it: a description and a JSON
    schema of the parameters. The schema repeats the lot ID pattern and allows no other
    argument. A tool that only reads needs no confirmation by a person.

    Returns:
        The new tool, now also in ``TOOLS`` under its name.
    """
    spec = ToolSpec(
        name="get_deviations",
        function=get_deviations,
        description="List the deviations recorded for one production lot, for example L2604-022.",
        parameters={
            "type": "object",
            "properties": {
                "lot_id": {
                    "type": "string",
                    "pattern": f"^{LOT_ID_PATTERN.pattern}$",
                    "description": "Lot ID such as L2604-022",
                }
            },
            "required": ["lot_id"],
            "additionalProperties": False,
        },
        requires_confirmation=False,
    )
    TOOLS[spec.name] = spec
    return spec
