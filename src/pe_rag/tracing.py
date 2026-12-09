"""Record what an agent did: model calls, tool calls, checks, status, time and tokens.

A trace answers the questions asked after every surprising agent answer: which tool was
called with which arguments, what came back, and what it cost. ``Tracer`` is a LangChain
callback handler. LangChain calls it at the start and end of every model call and tool
call, also inside an agent, and it writes one event per call.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

# The name of the custom LangChain event that adds a row to the trace.
TRACE_EVENT = "trace_event"


@dataclass
class TraceEvent:
    """One recorded step."""

    kind: str  # "llm", "tool" or "check"
    name: str
    inputs: Any
    output: str
    status: str = "ok"
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    call_id: str = ""  # the ID of a tool call, to match it with the model's request


def _text(message: Any) -> str:
    """The text of a message, or its proposed tool calls when it has no text."""
    content = getattr(message, "content", "")
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    calls = getattr(message, "tool_calls", None) or []
    proposed = [f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})" for c in calls]
    return text or "; ".join(proposed)


class Tracer(BaseCallbackHandler):
    """Collect trace events in memory and show or save them."""

    def __init__(self) -> None:
        """Start an empty trace."""
        self.events: list[TraceEvent] = []
        self._started: dict[UUID, tuple[float, Any]] = {}

    def record(
        self,
        kind: str,
        name: str,
        inputs: Any,
        output: str,
        status: str = "ok",
        latency_s: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        call_id: str = "",
    ) -> TraceEvent:
        """Add one event and return it."""
        event = TraceEvent(
            kind, name, inputs, output, status, latency_s, prompt_tokens, completion_tokens, call_id
        )
        self.events.append(event)
        return event

    # The callbacks of LangChain. Each start notes the time, each end writes the event.
    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[Any]], *, run_id: UUID, **kwargs: Any
    ) -> None:
        """Note the start of a model call and the last message it receives."""
        last = messages[0][-1] if messages and messages[0] else None
        self._started[run_id] = (time.perf_counter(), _text(last) if last is not None else "")

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a model call with its answer or proposed tool calls, tokens and time."""
        start, inputs = self._started.pop(run_id, (time.perf_counter(), ""))
        generation = response.generations[0][0] if response.generations else None
        message = getattr(generation, "message", None)
        tokens = getattr(message, "usage_metadata", None) or {}
        name = (getattr(message, "response_metadata", None) or {}).get("model_name", "model")
        self.record(
            "llm",
            name,
            inputs,
            _text(message),
            "ok",
            time.perf_counter() - start,
            int(tokens.get("input_tokens", 0) or 0),
            int(tokens.get("output_tokens", 0) or 0),
        )

    def on_custom_event(self, name: str, data: Any, *, run_id: UUID, **kwargs: Any) -> None:
        """Record an event that the agent's guard rails report, such as a blocked call."""
        if name == TRACE_EVENT and isinstance(data, dict):
            self.record(**data)

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, *, run_id: UUID, **kwargs: Any
    ) -> None:
        """Note the start of a tool call with its name, arguments and call ID."""
        inputs = kwargs.get("inputs") or input_str
        name = serialized.get("name", "tool")
        call_id = kwargs.get("tool_call_id") or ""
        self._started[run_id] = (time.perf_counter(), (name, inputs, call_id))

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a tool call with its result and time."""
        self._end_tool(run_id, getattr(output, "content", output), "ok")

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a tool call that raised an error."""
        self._end_tool(run_id, f"{type(error).__name__}: {error}", "error")

    def _end_tool(self, run_id: UUID, output: Any, status: str) -> None:
        start, (name, inputs, call_id) = self._started.pop(
            run_id, (time.perf_counter(), ("tool", "", ""))
        )
        text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
        self.record(
            "tool", name, inputs, text, status, time.perf_counter() - start, call_id=call_id
        )

    @property
    def total_tokens(self) -> int:
        """Prompt and completion tokens of all model calls."""
        return sum(e.prompt_tokens + e.completion_tokens for e in self.events)

    def rows(self, width: int = 70) -> list[dict[str, Any]]:
        """Return the events as table rows with shortened inputs and outputs."""

        def short(value: Any) -> str:
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            text = " ".join(text.split())
            return text if len(text) <= width else text[: width - 3] + "..."

        return [
            {
                "step": i,
                "kind": e.kind,
                "name": e.name,
                "status": e.status,
                "inputs": short(e.inputs),
                "output": short(e.output),
                "latency_s": round(e.latency_s, 3),
                "tokens": e.prompt_tokens + e.completion_tokens,
            }
            for i, e in enumerate(self.events, start=1)
        ]

    def summary(self) -> str:
        """One line: number of model and tool calls, tokens and time."""
        llm = sum(e.kind == "llm" for e in self.events)
        tools = sum(e.kind == "tool" for e in self.events)
        seconds = sum(e.latency_s for e in self.events)
        return (
            f"{llm} model calls, {tools} tool calls, {self.total_tokens:,} tokens, {seconds:.2f} s"
        )

    def save_jsonl(self, path: Path) -> Path:
        """Write one JSON object per event, for later analysis."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(asdict(event), ensure_ascii=False, default=str) + "\n")
        return path
