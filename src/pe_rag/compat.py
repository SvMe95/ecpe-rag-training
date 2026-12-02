"""Ask the configured endpoint what it supports, and write the answers into a report.

The course code needs six things from an endpoint: chat, structured output with a JSON
schema, tool calls, answers that use tool results, embeddings, and a model that follows
the rules of a prompt. Models also differ in the optional parameters they accept. This
module tries each feature with one or two small requests and writes down what happened,
so the instructor knows before the course day what the participants will see.

The report contains no secret: the API key is never printed, and anything that looks
like a key is removed from error messages.
"""

from __future__ import annotations

import json
import platform
import socket
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from importlib import metadata
from typing import Any
from urllib.parse import urlparse

from pe_rag import colab
from pe_rag.agent import Agent
from pe_rag.chunking import Chunk
from pe_rag.config import Settings, describe_settings, get_settings, in_colab
from pe_rag.embeddings import ApiEmbedder
from pe_rag.evaluation import judge_answer
from pe_rag.generation import ABSTAIN, generate_answer
from pe_rag.llm import (
    _ADAPTED,
    LLMClient,
    _Adaptation,
    adaptations,
    check_endpoint,
    explain_error,
    scrub,
    usage_summary,
)
from pe_rag.session import PLAN_B, offline_reason
from pe_rag.tools import tool_schemas
from pe_rag.vectorstore import SearchHit

PACKAGES = ("openai", "numpy", "pandas", "matplotlib", "pdfplumber", "pypdf", "python-docx")
LIMIT_HEADERS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
)
ONE_SENTENCE = [
    {
        "role": "user",
        "content": "Describe the task of a power module in an inverter in one sentence.",
    }
]
# A made-up context for the probe only; it is not part of the course corpus.
PROBE_TEXT = (
    "Probe fixture PF-7 is cleaned after every 500 test cycles. The contact force of "
    "each spring pin is 1.2 N. Fixtures are stored at 20 to 25 °C."
)
RECORD_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "limit_record",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "product": {"type": "string"},
                "value": {"type": "number"},
                "unit": {"type": "string"},
            },
            "required": ["product", "value", "unit"],
            "additionalProperties": False,
        },
    },
}


def _short(text: str, limit: int = 160) -> str:
    """Return a text on one line, cut to ``limit`` characters."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _versions() -> str:
    """Name the version of each package; a loaded version that differs is named too."""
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
    """Collects the lines of the report; one failed probe never stops the others."""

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


def _chat_probes(report: _Report, llm: LLMClient) -> None:
    """Chat, optional parameters, variation between answers and rate limits."""

    def first() -> tuple[str, str]:
        reply = llm.chat(ONE_SENTENCE, max_tokens=120)
        detail = (
            f"model reported: {reply.model}; {reply.prompt_tokens} + "
            f"{reply.completion_tokens} tokens; {reply.latency_s:.1f} s; "
            f"answer: {_short(reply.text, 110)}"
        )
        return ("ok" if reply.text.strip() else "EMPTY ANSWER"), detail

    def seed() -> tuple[str, str]:
        llm.chat(ONE_SENTENCE, max_tokens=120, seed=7)
        return ("left out by the client" if "seed" in adaptations() else "accepted"), ""

    def variation() -> tuple[str, str]:
        counts, seconds = [], []
        for temperature in (0.0, 1.0):
            replies = [
                llm.chat(ONE_SENTENCE, max_tokens=120, temperature=temperature) for _ in range(3)
            ]
            counts.append(len({r.text.strip() for r in replies}))
            seconds += [r.latency_s for r in replies]
        median = sorted(seconds)[len(seconds) // 2]
        detail = (
            f"3 requests each: {counts[0]} different answers at temperature 0, "
            f"{counts[1]} at temperature 1; median latency {median:.1f} s"
        )
        return "ok", detail

    def limits() -> tuple[str, str]:
        key = (llm.settings.llm_base_url, llm.settings.llm_model)
        payload = {
            "messages": ONE_SENTENCE,
            "max_tokens": 120,
            "temperature": 0.0,
            "seed": None,
            "response_format": None,
            "tools": None,
        }
        kwargs = llm._request(payload, _ADAPTED.setdefault(key, _Adaptation()))
        raw = llm._openai().chat.completions.with_raw_response.create(**kwargs)
        usage = raw.parse().usage
        details = getattr(usage, "completion_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", None)
        hidden = "not reported" if reasoning is None else str(reasoning)
        return "ok", f"{_limit_headers(raw.headers)}; hidden reasoning tokens: {hidden}"

    report.probe("Chat", first)
    report.probe("Seed", seed)
    report.probe("Variation", variation)
    report.probe("Chat rate limits", limits)
    made = adaptations()
    report.add("Temperature", "left out by the client" if "temperature" in made else "accepted")
    effort = llm.settings.reasoning_effort or "(not configured)"
    changed = "reasoning_effort" in made or "tools_effort" in made
    report.add("Reasoning effort", f"{effort}: {'changed by the client' if changed else 'kept'}")
    name = "max_tokens" if "token_limit" in made else "max_completion_tokens"
    budget = "; budget raised for hidden reasoning" if "max_tokens" in made else ""
    report.add("Token limit", f"sent as {name}{budget}")


def _structure_probes(report: _Report, llm: LLMClient) -> None:
    """JSON schema output, tool calls and one complete agent run with a tool."""

    def schema() -> tuple[str, str]:
        text = "Extract the limit: the SH750 has a maximum junction temperature of 175 °C."
        reply = llm.chat([{"role": "user", "content": text}], response_format=RECORD_SCHEMA)
        try:
            record = json.loads(reply.text)
        except json.JSONDecodeError:
            return "NO VALID JSON", reply.text
        complete = isinstance(record, dict) and set(record) == {"product", "value", "unit"}
        return ("ok" if complete else "WRONG FIELDS"), json.dumps(record, ensure_ascii=False)

    def tool_call() -> tuple[str, str]:
        question = "Show the end-of-line test results of the lots L2604-022 and L2604-021."
        reply = llm.chat(
            [{"role": "user", "content": question}],
            tools=tool_schemas(["get_lot_test_results", "search_documents"]),
        )
        calls = [f"{c.name}({json.dumps(c.arguments)})" for c in reply.tool_calls]
        good = bool(calls) and all(c.name == "get_lot_test_results" for c in reply.tool_calls)
        detail = f"{len(calls)} call(s) in one reply: {'; '.join(calls) or _short(reply.text)}"
        return ("ok" if good else "NO OR WRONG TOOL CALL"), detail

    def agent() -> tuple[str, str]:
        question = "Which test step failed most often in lot L2604-022, and how many modules?"
        run = Agent(llm, tools=["get_lot_test_results"]).run(question)
        detail = (
            f"stop: {run.stop_reason}; tools: {run.tools_used}; output check: "
            f"{run.output_check}; answer: {_short(run.answer, 150)}"
        )
        good = run.stop_reason == "answered" and run.tools_used == ["get_lot_test_results"]
        return ("ok" if good else "CHECK"), detail

    report.probe("JSON schema", schema)
    report.probe("Tool call", tool_call)
    report.probe("Agent with a tool", agent)


def _rag_probes(report: _Report, llm: LLMClient) -> None:
    """Embeddings, a cited answer, the refusal rule, a closed-book answer and the judge."""
    chunk = Chunk("TS-900-A#0", "TS-900-A", PROBE_TEXT, {"title": "Probe sheet", "revision": "A"})
    hits = [SearchHit(chunk, 1.0, 1, "probe")]

    def embedding() -> tuple[str, str]:
        embedder = ApiEmbedder(llm.settings)
        start = time.perf_counter()
        vectors = embedder.embed(
            [
                "The sinter pressure is 20 MPa.",
                "Silver sintering uses a pressure of 20 megapascals.",
                "The canteen opens at noon.",
            ]
        )
        first = time.perf_counter() - start
        similar, unrelated = float(vectors[0] @ vectors[1]), float(vectors[0] @ vectors[2])
        start = time.perf_counter()
        embedder.embed([f"{PROBE_TEXT} Variant {i}." for i in range(64)])
        batch = time.perf_counter() - start
        detail = (
            f"{vectors.shape[1]} dimensions; similar pair {similar:.2f}, unrelated pair "
            f"{unrelated:.2f}; 3 texts in {first:.1f} s, 64 texts in {batch:.1f} s"
        )
        return ("ok" if similar > unrelated else "CHECK"), detail

    def embedding_limits() -> tuple[str, str]:
        llm.embed(["probe"])  # creates the embedding client
        raw = llm._embedding_client.embeddings.with_raw_response.create(
            model=llm.settings.embedding_model, input=["probe"]
        )
        return "ok", _limit_headers(raw.headers)

    def cited() -> tuple[str, str]:
        answer = generate_answer("How often is probe fixture PF-7 cleaned?", hits, llm)
        good = answer.citations == ["TS-900-A"] and "500" in answer.text
        return ("ok" if good else "CHECK"), f"citations {answer.citations}; {answer.text}"

    def refusal() -> tuple[str, str]:
        answer = generate_answer("Who supplies the spring pins of fixture PF-7?", hits, llm)
        exact = answer.text.strip().strip('"') == ABSTAIN
        return ("exact refusal sentence" if exact else "OTHER WORDING"), answer.text

    def closed_book() -> tuple[str, str]:
        # The question of step W1.4, word for word: the text of that step depends on the answer.
        question = (
            "What is the maximum operating junction temperature of the Varnholt SH1200 module?"
        )
        reply = llm.chat([{"role": "user", "content": question}])
        invents = "°C" in reply.text or "degrees" in reply.text.lower()
        return ("names a value" if invents else "names no value"), reply.text

    def judge() -> tuple[str, str]:
        question, reference = "How often is probe fixture PF-7 cleaned?", "Every 500 cycles."
        good = judge_answer(question, "After every 500 cycles [TS-900-A].", reference, hits, llm)
        bad = judge_answer(question, "Once a year [TS-900-A].", reference, hits, llm)
        detail = (
            f"right answer: faithfulness {good.get('faithfulness')}, correctness "
            f"{good.get('correctness')}; wrong answer: faithfulness "
            f"{bad.get('faithfulness')}, correctness {bad.get('correctness')}"
        )
        separates = good.get("correctness", 0) > bad.get("correctness", 9)
        return ("ok" if separates else "CHECK"), detail

    if llm.settings.embedding_model:
        report.probe("Embeddings", embedding)
        report.probe("Embedding rate limits", embedding_limits)
    else:
        report.add("Embeddings", "local model", "no EMBEDDING_MODEL in the settings")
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
        return "ok", f"HTTP {status} without a key; 401 is the expected answer"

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

    The run sends about 25 small requests and takes about one minute. In the offline
    mode nothing is sent and the report says so.

    Args:
        settings: Settings to test; read from the environment if omitted.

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
    # The session start may have gone offline although the settings allow live requests.
    live = replace(s, offline=False)
    why = offline_reason() if s.offline else ""
    if s.offline and why == PLAN_B:
        report.add(
            "Nothing was tested",
            "plan B is on.",
            "Set OFFLINE = False in step S4, run it again, then this cell.",
        )
    elif s.offline and not why:
        report.add(
            "Nothing was tested",
            "TRAINING_OFFLINE=1 is set.",
            "Remove it from the environment and .env, run step S4 again, then this cell.",
        )
    elif not live.can_call:
        report.add(
            "Nothing was tested",
            "no API key is set.",
            "Create the Colab secret LLM_API_KEY with notebook access, run step S4 again, "
            "then this cell.",
        )
    elif s.offline and not _connection_probes(report, live):
        # The four lines above show where the way to the endpoint ends.
        report.add("Features", "not tested", "The endpoint does not accept requests yet.")
    else:
        if s.offline:
            report.lines.append("The endpoint answers now, so this report tests it live.")
        start = time.perf_counter()
        llm = LLMClient(live)
        _chat_probes(report, llm)
        _structure_probes(report, llm)
        _rag_probes(report, llm)
        report.add("Client adaptations", ", ".join(adaptations()) or "none")
        report.lines += ["", usage_summary(s), f"Run time: {time.perf_counter() - start:.0f} s"]
    return "\n".join([*head, *report.lines, "===== to this line ====="])
