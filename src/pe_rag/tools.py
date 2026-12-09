"""The four agent tools as LangChain tools.

Every tool is a plain Python function plus a description and a JSON schema that tell
the model what the tool does and which arguments it takes. ``StructuredTool`` joins the
three into one LangChain tool:

* ``search_documents``: the RAG pipeline as a tool.
* ``get_lot_test_results``: a read-only lookup in ``data/production.sqlite``.
* ``estimate_junction_temperature``: a steady-state estimate from loss power
  and the thermal resistance chain.
* ``draft_quality_ticket``: returns a draft only, after explicit human
  confirmation. It writes nothing.

A fifth read-only tool joins only when a notebook registers it: ``analyse_failure_rates``, a
p-chart and a test of two failure rates for step W5.7. It is also the pattern for a new tool.

The model only proposes calls. The middleware of ``pe_rag.agent`` decides whether a call runs.
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from collections.abc import Callable, Iterable
from typing import Any

from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from pe_rag.config import DB_PATH

LOT_ID_PATTERN = re.compile(r"L\d{4}-\d{3}")
FILTER_KEYS = ("product", "doc_type", "revision", "current_only", "doc_number")
# The document types of data/corpus/manifest.csv. The tool definition lists them for the model,
# and search_documents refuses any other value: a filter on a type that does not exist would
# find nothing, and the model could not tell an empty result from a wrong argument.
DOC_TYPES = (
    "datasheet",
    "process_specification",
    "work_instruction",
    "test_report",
    "8d_report",
    "failure_analysis_report",
    "fmea_excerpt",
    "maintenance_log",
    "supplier_quality_agreement",
    "application_note",
)
SEVERITIES = ("minor", "major", "critical")
DATA_NOTICE = "Fictional training data - not for engineering use"

_pipeline: Any = None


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
        ValueError: If a filter key or the document type is unknown.
    """
    from pe_rag.retrieval import infer_filters

    unknown = sorted(set(filters or {}) - set(FILTER_KEYS))
    if unknown:
        raise ValueError(f"unknown filter keys {unknown}. Allowed: {', '.join(FILTER_KEYS)}")
    doc_type = (filters or {}).get("doc_type")
    if doc_type is not None and doc_type not in DOC_TYPES:
        # The model reads this message as the tool result and can repeat the call correctly.
        raise ValueError(f"unknown doc_type {doc_type!r}. Allowed: {', '.join(DOC_TYPES)}")
    combined = infer_filters(query) | dict(filters or {})
    if "revision" in combined:
        # A named revision may be a superseded one, so the current-only rule is lifted.
        combined.pop("current_only", None)
    docs = get_pipeline().retrieve(query, k=max(1, min(int(k), 10)), filters=combined)
    results = [
        {
            "rank": rank,
            "doc_id": doc.metadata["doc_id"],
            "title": doc.metadata["title"],
            "revision": doc.metadata["revision"],
            "is_current": doc.metadata["is_current"],
            "text": doc.page_content[:1200],
        }
        for rank, doc in enumerate(docs, start=1)
    ]
    return {"query": query, "filters": combined, "results": results}


def connect_read_only() -> sqlite3.Connection:
    """Open the production database read-only.

    ``mode=ro`` makes SQLite refuse every write, so a wrong or manipulated tool
    call cannot change production data.
    """
    uri = DB_PATH.resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


def _percent(part: int, whole: int) -> float:
    """Return a share in percent with one decimal place, a final five rounded up."""
    return (2000 * part + whole) // (2 * whole) / 10


def get_lot_test_results(lot_id: str) -> dict[str, Any]:
    """Look up a production lot and its end-of-line test results (read-only).

    Args:
        lot_id: Lot number of the form ``L<yymm>-<nnn>``, e.g. ``L2607-031``.

    Returns:
        Lot data, results per test step, yield and linked deviations, or
        ``found: False`` if the lot does not exist. ``worst_value`` is the
        worst single measurement of a step. It lies beyond ``limit_value``
        whenever ``failed`` is above zero.

    Raises:
        ValueError: If ``lot_id`` does not have the expected form.
    """
    lot_id = lot_id.strip().upper()
    if not LOT_ID_PATTERN.fullmatch(lot_id):
        raise ValueError(f"lot_id {lot_id!r} does not have the form L2607-031")
    con = connect_read_only()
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
        "yield_percent": _percent(tested - failed, tested) if tested else None,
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
            "one switch. Heat coupling between switches is neglected",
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
    """Return a draft quality ticket. Needs human confirmation and writes nothing.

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


# The tools that run only after a person approved the exact arguments.
NEEDS_CONFIRMATION = {"draft_quality_ticket"}


def make_tool(
    function: Callable[..., dict[str, Any]],
    name: str,
    description: str,
    parameters: dict[str, Any],
) -> StructuredTool:
    """Join a function, its description and the JSON schema of its arguments into a tool.

    Args:
        function: The Python function that does the work.
        name: The name the model calls the tool by.
        description: What the model reads about the tool.
        parameters: JSON schema of the arguments.

    Returns:
        The LangChain tool. The model receives its name, description and schema.
    """
    return StructuredTool.from_function(
        func=function, name=name, description=description, args_schema=parameters
    )


def _number(description: str) -> dict[str, str]:
    """Return the schema of a number parameter. The description tells the model the unit."""
    return {"type": "number", "description": description}


TOOLS: dict[str, StructuredTool] = {
    tool.name: tool
    for tool in [
        make_tool(
            search_documents,
            "search_documents",
            "Search datasheets, specifications, work instructions, reports and "
            "agreements of a power module company. Returns passages with document IDs.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for."},
                    "filters": {
                        "type": "object",
                        "description": "Optional metadata filters.",
                        "properties": {
                            "product": {"type": "string", "enum": ["SH750", "SH1200", "IH1200"]},
                            "doc_type": {"type": "string", "enum": list(DOC_TYPES)},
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
        make_tool(
            get_lot_test_results,
            "get_lot_test_results",
            "Read end-of-line test results, yield and deviations of one production lot. "
            "Per test step, worst_value is the worst single measurement. It lies beyond "
            "limit_value when failed is above zero.",
            {
                "type": "object",
                "properties": {"lot_id": {"type": "string", "pattern": r"^L\d{4}-\d{3}$"}},
                "required": ["lot_id"],
                "additionalProperties": False,
            },
        ),
        make_tool(
            estimate_junction_temperature,
            "estimate_junction_temperature",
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
        make_tool(
            draft_quality_ticket,
            "draft_quality_ticket",
            "Prepare a draft quality ticket. A person must approve the call. "
            "The draft is not stored or sent.",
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
        ),
    ]
}


def tool_schemas(names: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Return the definitions that the model receives for the named tools (default: all)."""
    return [convert_to_openai_tool(TOOLS[name]) for name in (names or TOOLS)]


# A statistics tool on the pattern of the four above (decision 191): a p-chart of the failure
# rate per lot, as on a shop floor, and a test of two failure rates before and after a change.
# It is not one of the four built-in tools: it joins TOOLS only when
# register_failure_rate_tool() is called, so the other agents of walkthrough W5 keep their four.
TEST_STEPS = ("isolation", "static", "dynamic", "partial_discharge", "thermal_impedance")
LOT_PRODUCTS = ("SH750", "SH1200", "IH1200-450", "IH1200-600")
DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")


def _two_rates(before: tuple[int, int], after: tuple[int, int]) -> dict[str, Any]:
    """Compare two failure rates with the two-proportion z-test of a normal approximation.

    Args:
        before: Failed and tested parts before the change.
        after: Failed and tested parts after the change.

    Returns:
        Both rates in percent, the z value and the two-sided p-value.
    """
    (f1, n1), (f2, n2) = before, after
    pooled = (f1 + f2) / (n1 + n2)
    spread = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2)) if 0 < pooled < 1 else 0.0
    z = (f2 / n2 - f1 / n1) / spread if spread else 0.0
    return {
        "before": {"tested": n1, "failed": f1, "rate_percent": round(100 * f1 / n1, 3)},
        "after": {"tested": n2, "failed": f2, "rate_percent": round(100 * f2 / n2, 3)},
        "z": round(z, 2),
        "p_value": round(math.erfc(abs(z) / math.sqrt(2)), 4),
    }


def analyse_failure_rates(
    product: str, test_step: str, change_date: str | None = None
) -> dict[str, Any]:
    """Chart the failure rate per lot of one end-of-line test and test a change (read-only).

    The p-chart puts the failure rate of each lot, in the order the lots started, against the
    mean rate of all lots. Its upper control limit lies three standard deviations of a binomial
    share above the mean and widens for small lots. A lot above it is out of control and worth
    a look for a special cause. With ``change_date`` the tool also compares the lots before
    and after that date with a two-proportion z-test, once with all lots and once without the
    lots that are out of control, because a few such lots can carry a difference on their own.

    Args:
        product: Product of the lots, such as ``SH1200`` or ``IH1200-600``.
        test_step: End-of-line test step, such as ``thermal_impedance``.
        change_date: Optional date ``YYYY-MM-DD`` of a change, such as a new specification.

    Returns:
        Mean rate, the lots with rate and limits, the lots out of control and, with a date,
        the comparison before and after.

    Raises:
        ValueError: For an unknown product, test step or a date of another form.
    """
    if product not in LOT_PRODUCTS:
        raise ValueError(f"product {product!r} is not one of {', '.join(LOT_PRODUCTS)}")
    if test_step not in TEST_STEPS:
        raise ValueError(f"test_step {test_step!r} is not one of {', '.join(TEST_STEPS)}")
    if change_date is not None and not DATE_PATTERN.fullmatch(change_date):
        raise ValueError(f"change_date {change_date!r} does not have the form 2026-06-01")
    con = connect_read_only()
    try:
        rows = con.execute(
            "SELECT l.lot_id, l.start_date, e.tested, e.failed FROM eol_results e "
            "JOIN lots l USING (lot_id) WHERE l.product_id = ? AND e.test_step = ? "
            "ORDER BY l.start_date, l.lot_id",
            (product, test_step),
        ).fetchall()
    finally:
        con.close()
    tested = sum(row["tested"] for row in rows)
    failed = sum(row["failed"] for row in rows)
    mean = failed / tested if tested else 0.0
    lots = []
    for row in rows:
        sigma = math.sqrt(mean * (1 - mean) / row["tested"])
        rate = row["failed"] / row["tested"]
        upper = mean + 3 * sigma
        lots.append(
            {
                "lot_id": row["lot_id"],
                "start_date": row["start_date"],
                "tested": row["tested"],
                "failed": row["failed"],
                "rate_percent": round(100 * rate, 3),
                "upper_limit_percent": round(100 * upper, 3),
                "out_of_control": rate > upper,
            }
        )
    result: dict[str, Any] = {
        "product": product,
        "test_step": test_step,
        "lots": len(lots),
        "tested": tested,
        "failed": failed,
        "mean_rate_percent": round(100 * mean, 3),
        "out_of_control": [lot["lot_id"] for lot in lots if lot["out_of_control"]],
        "per_lot": lots,
        "data_notice": DATA_NOTICE,
    }
    if change_date is not None:

        def totals(keep: Callable[[dict[str, Any]], bool]) -> tuple[int, int]:
            chosen = [lot for lot in lots if keep(lot)]
            return sum(lot["failed"] for lot in chosen), sum(lot["tested"] for lot in chosen)

        before = totals(lambda lot: lot["start_date"] < change_date)
        after = totals(lambda lot: lot["start_date"] >= change_date)
        if before[1] and after[1]:
            result["change_date"] = change_date
            result["before_after"] = _two_rates(before, after)
            calm_before = totals(
                lambda lot: lot["start_date"] < change_date and not lot["out_of_control"]
            )
            calm_after = totals(
                lambda lot: lot["start_date"] >= change_date and not lot["out_of_control"]
            )
            result["before_after_without_out_of_control"] = _two_rates(calm_before, calm_after)
        else:
            result["change_date_note"] = "No lots on one side of the date, so no comparison."
    return result


def register_failure_rate_tool() -> StructuredTool:
    """Offer ``analyse_failure_rates`` to the agent as a further read-only tool.

    Returns:
        The new tool, now also in ``TOOLS`` under its name.
    """
    tool = make_tool(
        function=analyse_failure_rates,
        name="analyse_failure_rates",
        description=(
            "Statistical process control of end-of-line failures: a p-chart of the failure "
            "rate per lot of one product and test step, with the lots above the 3-sigma upper "
            "control limit, and optionally a two-proportion z-test of the lots before and "
            "after a change date, with and without the out-of-control lots. Read-only."
        ),
        parameters={
            "type": "object",
            "properties": {
                "product": {"type": "string", "enum": list(LOT_PRODUCTS)},
                "test_step": {"type": "string", "enum": list(TEST_STEPS)},
                "change_date": {
                    "type": "string",
                    "pattern": r"^\d{4}-\d{2}-\d{2}$",
                    "description": "Optional date of a change, such as a new specification.",
                },
            },
            "required": ["product", "test_step"],
            "additionalProperties": False,
        },
    )
    TOOLS[tool.name] = tool
    return tool
