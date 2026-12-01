"""Record what an agent did: model calls, tool calls, checks, status, time and tokens.

A trace answers the questions asked after every surprising agent answer:
which tool was called with which arguments, what came back, and what it cost.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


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


class Tracer:
    """Collect trace events in memory and show or save them."""

    def __init__(self) -> None:
        """Start an empty trace."""
        self.events: list[TraceEvent] = []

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
    ) -> TraceEvent:
        """Add one event and return it."""
        event = TraceEvent(
            kind, name, inputs, output, status, latency_s, prompt_tokens, completion_tokens
        )
        self.events.append(event)
        return event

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
