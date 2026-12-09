"""A stand-in for an OpenAI-compatible endpoint, for tests without network access.

The server answers the two requests the course uses, ``/v1/chat/completions`` and
``/v1/embeddings``, over real HTTP on this computer. Chat answers come from the
rule-based stand-in of ``stub_model.py``, embeddings from a hashed bag of words, so
no model is needed.
``Rules`` makes the server as strict as a real model: it can reject parameters, accept
only some reasoning efforts, or allow tool calls only without reasoning. The tests use it
to check that the client adapts, and that the notebooks run "live" from the first to the
last cell.

Run it by hand to try the notebooks without a key::

    python tests/mock_endpoint.py --port 8765 --profile strict
    # then, in another shell:
    # LLM_BASE_URL=http://127.0.0.1:8765/v1 LLM_API_KEY=test LLM_MODEL=mock-chat \
    #   EMBEDDING_MODEL=mock-embedding jupyter lab
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import threading
import zlib
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import stub_model

EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


@dataclass
class Rules:
    """How strict the mock endpoint is; the default accepts every request."""

    api_key: str = ""  # if set, every request must carry this key
    rejects: frozenset[str] = frozenset()  # parameters answered with HTTP 400
    efforts: tuple[str, ...] = EFFORTS  # the reasoning efforts the model accepts
    default_effort: str = "medium"  # the effort when a request names none
    tools_need_effort_none: bool = False  # tool calls only without reasoning
    temperature_needs_effort_none: bool = False  # a temperature only without reasoning
    dimensions: int = 1536  # width of the embedding vectors
    busy_first: int = 0  # answer this many requests with HTTP 429 first
    keep_label: bool = False  # keep the [STUB] label of the stand-in in chat answers


PROFILES = {
    "plain": Rules(),
    # A reasoning model as strict as the model page of the course model describes it.
    "strict": Rules(
        efforts=("none", "low", "medium", "high", "xhigh", "max"),
        tools_need_effort_none=True,
        temperature_needs_effort_none=True,
    ),
    # A model that takes neither temperature nor seed, whatever the effort.
    "no_sampling": Rules(rejects=frozenset({"temperature", "seed"}), tools_need_effort_none=True),
}


def embed_text(text: str, dimensions: int) -> np.ndarray:
    """Return a deterministic unit vector: texts that share words lie close together."""
    vector = np.zeros(dimensions, dtype=np.float32)
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vector[zlib.crc32(word.encode()) % dimensions] += 1.0
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        vector[0] = 1.0
        return vector
    return vector / norm


def _error(status: int, message: str, param: str | None = None, code: str = "") -> tuple[int, dict]:
    kind = "invalid_request_error" if status == 400 else "api_error"
    return status, {"error": {"message": message, "type": kind, "param": param, "code": code}}


@dataclass
class MockEndpoint:
    """An HTTP server on a free local port; ``requests`` records what it received."""

    rules: Rules = field(default_factory=Rules)
    port: int = 0
    requests: list[dict[str, Any]] = field(default_factory=list)
    lookups: list[str] = field(default_factory=list)  # GET requests, for example /v1/models/x
    _server: ThreadingHTTPServer | None = None
    _busy_left: int = 0

    @property
    def base_url(self) -> str:
        """Return the address to use as ``LLM_BASE_URL``."""
        if self._server is None:
            raise RuntimeError("the mock endpoint is not running")
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def start(self) -> MockEndpoint:
        """Start the server in a background thread."""
        endpoint = self
        self._busy_left = self.rules.busy_first

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # keep the test output quiet
                return

            def _send(self, status: int, body: dict) -> None:
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("x-ratelimit-limit-requests", "5000")
                self.send_header("x-ratelimit-limit-tokens", "2000000")
                self.send_header("x-ratelimit-remaining-requests", "4999")
                self.send_header("x-ratelimit-remaining-tokens", "1999000")
                if status == 429:
                    self.send_header("retry-after-ms", "20")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802 (name set by http.server)
                key = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
                endpoint.lookups.append(self.path)
                if endpoint.rules.api_key and key != endpoint.rules.api_key:
                    self._send(*_error(401, "Incorrect API key provided.", code="invalid_api_key"))
                else:
                    self._send(200, {"id": self.path.rsplit("/", 1)[-1], "object": "model"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                key = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
                endpoint.requests.append({"path": self.path, "body": body, "key_sent": bool(key)})
                status, answer = endpoint.respond(self.path, body, key)
                self._send(status, answer)

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        """Stop the server."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def __enter__(self) -> MockEndpoint:
        """Start the server for a ``with`` block."""
        return self.start()

    def __exit__(self, *args: object) -> None:
        """Stop the server at the end of a ``with`` block."""
        self.stop()

    def respond(self, path: str, body: dict[str, Any], key: str) -> tuple[int, dict]:
        """Answer one request as the rules demand."""
        rules = self.rules
        if rules.api_key and key != rules.api_key:
            return _error(401, "Incorrect API key provided.", code="invalid_api_key")
        if self._busy_left > 0:
            self._busy_left -= 1
            return _error(429, "Rate limit reached. Please try again.", code="rate_limit_exceeded")
        if path.endswith("/embeddings"):
            return self._embeddings(body)
        if path.endswith("/chat/completions"):
            return self._chat(body)
        return _error(404, f"Unknown path {path}")

    def _embeddings(self, body: dict[str, Any]) -> tuple[int, dict]:
        texts = body.get("input", [])
        texts = [texts] if isinstance(texts, str) else list(texts)
        if any(not isinstance(t, str) or t == "" for t in texts):
            return _error(400, "'$.input' is invalid: an input text is empty.", "input")
        data = []
        for index, text in enumerate(texts):
            vector = embed_text(text, self.rules.dimensions)
            if body.get("encoding_format") == "base64":
                value: Any = base64.b64encode(vector.astype("<f4").tobytes()).decode()
            else:
                value = [float(x) for x in vector]
            data.append({"object": "embedding", "index": index, "embedding": value})
        tokens = sum(stub_model.count_tokens(t) for t in texts)
        usage = {"prompt_tokens": tokens, "total_tokens": tokens}
        return 200, {"object": "list", "data": data, "model": body.get("model"), "usage": usage}

    def _rejection(self, body: dict[str, Any]) -> tuple[int, dict] | None:
        """Return the HTTP 400 answer of a strict model, or None if the request is fine."""
        rules = self.rules
        for name in sorted(rules.rejects):
            if name in body:
                return _error(
                    400,
                    f"Unsupported parameter: '{name}' is not supported with this model.",
                    name,
                    "unsupported_parameter",
                )
        effort = body.get("reasoning_effort", rules.default_effort)
        if "reasoning_effort" in body and effort not in rules.efforts:
            supported = ", ".join(f"'{e}'" for e in rules.efforts)
            return _error(
                400,
                f"Unsupported value: 'reasoning_effort' does not support '{effort}' with "
                f"this model. Supported values are: {supported}.",
                "reasoning_effort",
                "unsupported_value",
            )
        if rules.tools_need_effort_none and body.get("tools") and effort != "none":
            return _error(
                400,
                "Function tools are not supported in /v1/chat/completions when "
                "reasoning_effort is not 'none'. Use /v1/responses instead.",
                "tools",
            )
        if rules.temperature_needs_effort_none and "temperature" in body and effort != "none":
            return _error(
                400,
                "Unsupported parameter: 'temperature' is only supported with this model "
                "when reasoning effort is 'none'.",
                "temperature",
                "unsupported_parameter",
            )
        return None

    def _chat(self, body: dict[str, Any]) -> tuple[int, dict]:
        rejection = self._rejection(body)
        if rejection:
            return rejection
        payload = {
            "messages": body.get("messages", []),
            "temperature": body.get("temperature", 1.0),
            "max_tokens": body.get("max_completion_tokens", body.get("max_tokens", 700)),
            "response_format": body.get("response_format"),
            "tools": body.get("tools"),
            "seed": body.get("seed"),
        }
        answer = stub_model.respond(payload)
        text = answer["text"]
        if not self.rules.keep_label:
            text = text.replace(stub_model.LABEL + " ", "").replace(stub_model.LABEL, "")
        calls = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
            }
            for call in answer["tool_calls"]
        ]
        message: dict[str, Any] = {"role": "assistant", "content": text or None}
        if calls:
            message["tool_calls"] = calls
        prompt = stub_model.count_tokens(payload["messages"])
        completion = stub_model.count_tokens(text or calls)
        choice: dict[str, Any] = {
            "index": 0,
            "finish_reason": "tool_calls" if calls else "stop",
            "message": message,
        }
        if body.get("logprobs"):
            # Fixed first tokens, so that step W1.2 has a distribution to rescale.
            top = stub_model.FIRST_TOKENS[: int(body.get("top_logprobs") or 0)]
            choice["logprobs"] = {
                "content": [
                    {
                        "token": top[0][0] if top else "",
                        "logprob": top[0][1] if top else 0.0,
                        "bytes": None,
                        "top_logprobs": [
                            {"token": t, "logprob": lp, "bytes": None} for t, lp in top
                        ],
                    }
                ]
            }
        return 200, {
            "id": f"chatcmpl-mock-{len(self.requests)}",
            "object": "chat.completion",
            "created": 0,
            "model": f"{body.get('model', 'mock')}-2026-11-30",
            "choices": [choice],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        }


def main() -> None:
    """Serve until interrupted, for a manual dry run of the notebooks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="plain")
    parser.add_argument("--api-key", default="", help="accept only requests that carry this key")
    args = parser.parse_args()
    rules = replace(PROFILES[args.profile], api_key=args.api_key)
    endpoint = MockEndpoint(rules, port=args.port).start()
    print(f"Mock endpoint ({args.profile}) at {endpoint.base_url}; stop with Ctrl+C.")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        endpoint.stop()


if __name__ == "__main__":
    main()
