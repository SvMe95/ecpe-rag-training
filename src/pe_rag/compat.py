"""Ask the configured endpoint what it supports, and write the answers into a report.

The course code needs these things from an endpoint, all through LangChain: chat, structured
output with a JSON schema, tool calls, a complete agent run, embeddings, log probabilities of
the first token and a model that follows the rules of a prompt. This module tries each feature
with one or two small requests and writes down what happened, so the instructor knows before
the course day what the participants will see.

The report contains no secret: the API key is never printed, and anything that looks
like a key is removed from error messages.
"""

from __future__ import annotations

import platform
import socket
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from importlib import metadata
from typing import Any
from urllib.parse import urlparse

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from pe_rag import colab
from pe_rag.agent import Agent
from pe_rag.config import Settings, describe_settings, get_settings, in_colab
from pe_rag.embeddings import get_embeddings
from pe_rag.evaluation import judge_answer
from pe_rag.generation import ABSTAIN, generate_answer
from pe_rag.llm import (
    check_endpoint,
    explain_error,
    get_chat_model,
    json_schema,
    scrub,
    usage_summary,
)
from pe_rag.tools import TOOLS
from pe_rag.walkthrough import next_token_probabilities

PACKAGES = (
    "langchain",
    "langchain-core",
    "langchain-openai",
    "langchain-text-splitters",
    "langchain-classic",
    "langgraph",
    "openai",
    "numpy",
    "pandas",
    "matplotlib",
    "pdfplumber",
    "pypdf",
    "python-docx",
)
LIMIT_HEADERS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
)
ONE_SENTENCE = "Describe the task of a power module in an inverter in one sentence."
# A made-up context for the probe only. It is not part of the course corpus.
PROBE_TEXT = (
    "Probe fixture PF-7 is cleaned after every 500 test cycles. The contact force of "
    "each spring pin is 1.2 N. Fixtures are stored at 20 to 25 °C."
)
RECORD_SCHEMA = json_schema(
    "limit_record",
    {"product": {"type": "string"}, "value": {"type": "number"}, "unit": {"type": "string"}},
)


def _short(text: str, limit: int = 160) -> str:
    """Return a text on one line, cut to ``limit`` characters."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _versions() -> str:
    """Name the version of each package. A loaded version that differs is named too."""
    found = []
    for name in PACKAGES:
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            found.append(f"{name} missing")
            continue
        loaded = getattr(sys.modules.get(name), "__version__", version)
        found.append(f"{name} {version}" + ("" if loaded == version else f" ({loaded} loaded)"))
    return ", ".join(found)


class _Report:
    """Collects the lines of the report. One failed probe never stops the others."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.lines: list[str] = []

    def add(self, feature: str, result: str, detail: str = "") -> None:
        """Add one line: the feature, what happened and an optional detail."""
        tail = f" | {_short(detail, 260)}" if detail else ""
        self.lines.append(f"{feature:<22}{result}{tail}")

    def probe(self, feature: str, action: Callable[[], tuple[str, str]]) -> None:
        """Run one probe and record its result, or the error in plain words."""
        try:
            result, detail = action()
        except Exception as exc:
            result, detail = "FAILED", scrub(explain_error(exc, self.settings))
        self.add(feature, result, detail)


def _limit_headers(headers: Any) -> str:
    found = [f"{name[12:]} {headers.get(name)}" for name in LIMIT_HEADERS if headers.get(name)]
    return ", ".join(found) or "the endpoint sent no rate-limit headers"


def _chat_probes(report: _Report, model: BaseChatModel) -> None:
    """Chat, variation between answers, rate limits and the first-token probabilities."""

    def first() -> tuple[str, str]:
        start = time.perf_counter()
        reply = model.invoke(ONE_SENTENCE)
        seconds = time.perf_counter() - start
        tokens = reply.usage_metadata or {}
        detail = (
            f"model reported: {reply.response_metadata.get('model_name')}, "
            f"{tokens.get('input_tokens')} + {tokens.get('output_tokens')} tokens, "
            f"{seconds:.1f} s, answer: {_short(reply.text, 110)}"
        )
        return ("ok" if reply.text.strip() else "EMPTY ANSWER"), detail

    def variation() -> tuple[str, str]:
        counts = []
        for temperature in (0.0, 1.0):
            replies = model.bind(temperature=temperature).batch([ONE_SENTENCE] * 3)
            counts.append(len({r.text.strip() for r in replies}))
        detail = (
            f"distinct answers out of 3: {counts[0]} at temperature 0, {counts[1]} at temperature 1"
        )
        return "ok", detail

    def limits() -> tuple[str, str]:
        reply = get_chat_model(report.settings, include_response_headers=True).invoke(ONE_SENTENCE)
        details = (reply.usage_metadata or {}).get("output_token_details") or {}
        hidden = details.get("reasoning", "not reported")
        headers = reply.response_metadata.get("headers") or {}
        return "ok", f"{_limit_headers(headers)}, hidden reasoning tokens: {hidden}"

    def first_tokens() -> tuple[str, str]:
        found = next_token_probabilities(model, "Name one metal for die attach. One word.")
        shown = ", ".join(f"{token!r} {p:.0%}" for token, p in found.items())
        return ("ok" if found else "NONE RETURNED"), shown

    report.probe("Chat", first)
    report.probe("Variation", variation)
    report.probe("Chat rate limits", limits)
    report.probe("First-token odds", first_tokens)
    report.add("Reasoning effort", report.settings.reasoning_effort or "(not configured)")


def _structure_probes(report: _Report, model: BaseChatModel) -> None:
    """JSON schema output, tool calls and one complete agent run with a tool."""

    def schema() -> tuple[str, str]:
        text = "Extract the limit: the SH750 has a maximum junction temperature of 175 °C."
        structured = model.with_structured_output(RECORD_SCHEMA, method="json_schema", strict=True)
        record = structured.invoke(text)
        complete = isinstance(record, dict) and set(record) == {"product", "value", "unit"}
        return ("ok" if complete else "WRONG FIELDS"), str(record)

    def tool_call() -> tuple[str, str]:
        question = "Show the end-of-line test results of the lots L2604-022 and L2604-021."
        tools = [TOOLS["get_lot_test_results"], TOOLS["search_documents"]]
        reply = model.bind_tools(tools).invoke(question)
        calls = [f"{c['name']}({c['args']})" for c in reply.tool_calls]
        good = bool(calls) and all(c["name"] == "get_lot_test_results" for c in reply.tool_calls)
        detail = f"{len(calls)} call(s) in one reply: {', '.join(calls) or _short(reply.text)}"
        return ("ok" if good else "NO OR WRONG TOOL CALL"), detail

    def agent() -> tuple[str, str]:
        question = "Which test step failed most often in lot L2604-022, and how many modules?"
        run = Agent(model, tools=["get_lot_test_results"]).run(question)
        detail = (
            f"stop: {run.stop_reason}, tools: {run.tools_used}, output check: "
            f"{run.output_check}, answer: {_short(run.answer, 150)}"
        )
        good = run.stop_reason == "answered" and run.tools_used == ["get_lot_test_results"]
        return ("ok" if good else "CHECK"), detail

    report.probe("JSON schema", schema)
    report.probe("Tool call", tool_call)
    report.probe("Agent with a tool", agent)


def _rag_probes(report: _Report, model: BaseChatModel) -> None:
    """Embeddings, a cited answer, the refusal rule, a closed-book answer and the judge."""
    probe = Document(PROBE_TEXT, metadata={"doc_id": "TS-900-A", "title": "Probe sheet"})
    docs = [probe]

    def embedding() -> tuple[str, str]:
        embeddings = get_embeddings(report.settings, cached=False)
        start = time.perf_counter()
        vectors = embeddings.embed_documents(
            [
                "The sinter pressure is 20 MPa.",
                "Silver sintering uses a pressure of 20 megapascals.",
                "The canteen opens at noon.",
            ]
        )
        first = time.perf_counter() - start
        similar = sum(a * b for a, b in zip(vectors[0], vectors[1], strict=True))
        unrelated = sum(a * b for a, b in zip(vectors[0], vectors[2], strict=True))
        start = time.perf_counter()
        embeddings.embed_documents([f"{PROBE_TEXT} Variant {i}." for i in range(64)])
        batch = time.perf_counter() - start
        detail = (
            f"{len(vectors[0])} dimensions, similar pair {similar:.2f}, unrelated pair "
            f"{unrelated:.2f}, 3 texts in {first:.1f} s, 64 texts in {batch:.1f} s"
        )
        return ("ok" if similar > unrelated else "CHECK"), detail

    def embedding_limits() -> tuple[str, str]:
        import openai

        s = report.settings
        client = openai.OpenAI(base_url=s.embedding_base_url, api_key=s.llm_api_key)
        raw = client.embeddings.with_raw_response.create(model=s.embedding_model, input=["probe"])
        return "ok", _limit_headers(raw.headers)

    def cited() -> tuple[str, str]:
        answer = generate_answer("How often is probe fixture PF-7 cleaned?", docs, model)
        good = answer.citations == ["TS-900-A"] and "500" in answer.text
        return ("ok" if good else "CHECK"), f"citations {answer.citations}, {answer.text}"

    def refusal() -> tuple[str, str]:
        answer = generate_answer("Who supplies the spring pins of fixture PF-7?", docs, model)
        exact = answer.text.strip().strip('"') == ABSTAIN
        return ("exact refusal sentence" if exact else "OTHER WORDING"), answer.text

    def closed_book() -> tuple[str, str]:
        # The question of step W1.4, word for word: the text of that step depends on the answer.
        question = "What is the maximum operating junction temperature of the SH1200 power module?"
        text = model.invoke(question).text
        invents = "°C" in text or "degrees" in text.lower()
        return ("names a value" if invents else "names no value"), text

    def judge() -> tuple[str, str]:
        question, reference = "How often is probe fixture PF-7 cleaned?", "Every 500 cycles."
        good = judge_answer(question, "After every 500 cycles [TS-900-A].", reference, docs, model)
        bad = judge_answer(question, "Once a year [TS-900-A].", reference, docs, model)
        detail = (
            f"right answer: faithfulness {good.get('faithfulness')}, correctness "
            f"{good.get('correctness')}, wrong answer: faithfulness "
            f"{bad.get('faithfulness')}, correctness {bad.get('correctness')}"
        )
        separates = good.get("correctness", 0) > bad.get("correctness", 9)
        return ("ok" if separates else "CHECK"), detail

    if report.settings.embedding_model:
        report.probe("Embeddings", embedding)
        report.probe("Embedding rate limits", embedding_limits)
    else:
        report.add("Embeddings", "NOT SET", "no EMBEDDING_MODEL in the settings, W2 to W5 need one")
    report.probe("Cited answer", cited)
    report.probe("Refusal rule", refusal)
    report.probe("Closed-book answer", closed_book)
    report.probe("Judge", judge)


def _connection_probes(report: _Report, settings: Settings) -> bool:
    """Follow the way to the endpoint step by step: name, port, HTTPS and the key.

    Returns:
        True if the endpoint accepts the key and knows the model.
    """
    url = urlparse(settings.llm_base_url)
    host = url.hostname or ""
    port = url.port or (443 if url.scheme == "https" else 80)
    accepted = []

    def name() -> tuple[str, str]:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        return "ok", f"{host}: {', '.join(sorted({entry[4][0] for entry in found})[:3])}"

    def network() -> tuple[str, str]:
        with socket.create_connection((host, port), timeout=10):
            return "ok", f"port {port} accepts a connection"

    def https() -> tuple[str, str]:
        address = settings.llm_base_url.rstrip("/") + "/models"
        request = urllib.request.Request(address, headers={"User-Agent": "course-check"})
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                status = response.status
        except urllib.error.HTTPError as error:
            status = error.code
        return "ok", f"HTTP {status} without a key, 401 is the expected answer"

    def key() -> tuple[str, str]:
        kind, problem = check_endpoint(settings)
        if kind:
            return "FAILED", problem
        accepted.append(True)
        return "ok", f"the endpoint accepts the key and the model {settings.llm_model}"

    report.probe("Name lookup", name)
    report.probe("Network", network)
    report.probe("HTTPS", https)
    report.probe("Key and model", key)
    return bool(accepted)


def compatibility_report(settings: Settings | None = None) -> str:
    """Try every feature the course needs and return the report as text.

    The run sends about 25 small requests and takes about one minute. Without a key
    nothing is sent and the report says so.

    Args:
        settings: Settings to test. Read from the environment if omitted.

    Returns:
        The report, framed by two marker lines so that it can be copied as one block.
    """
    s = settings or get_settings()
    report = _Report(s)
    where = "Google Colab" if in_colab() else platform.system()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    head = [
        "===== Compatibility report: copy from this line =====",
        f"Created {stamp} on {where}, Python {sys.version.split()[0]}",
        f"Packages: {_versions()}",
        *([f"Installation: {colab.LAST_INSTALL}"] if colab.LAST_INSTALL else []),
        describe_settings(s),
        "",
    ]
    if not s.can_call:
        report.add(
            "Nothing was tested",
            "no API key is set.",
            "Create the Colab secret LLM_API_KEY with notebook access, run step S4 again, "
            "then this cell.",
        )
    elif check_endpoint(s)[0]:
        # The endpoint does not accept requests: four probes show where the way to it ends.
        _connection_probes(report, s)
        report.add("Features", "not tested", "The endpoint does not accept requests yet.")
    else:
        start = time.perf_counter()
        model = get_chat_model(s)
        _chat_probes(report, model)
        _structure_probes(report, model)
        _rag_probes(report, model)
        report.lines += ["", usage_summary(s), f"Run time: {time.perf_counter() - start:.0f} s"]
    return "\n".join([*head, *report.lines, "===== to this line ====="])
