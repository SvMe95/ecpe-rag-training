"""One small client for every LLM call in the course.

The client speaks the OpenAI-compatible Chat Completions interface. Cloud APIs
and on-premises inference servers (for example vLLM, llama.cpp or Ollama) offer
this interface, so only the settings change when you switch between them.

Models and endpoints differ in the request parameters they accept: some refuse a
temperature, some want another name for the token limit, reasoning models take a
reasoning effort. The client sends the usual request first; when the endpoint
rejects a parameter, it changes that parameter once, says so in a note and keeps
the change for the rest of the session.

Offline mode (``TRAINING_OFFLINE=1``) answers from a response cache in
``data/cache/llm/`` that was recorded during a live run (``TRAINING_RECORD=1``).
Where no recording exists, a clearly labelled deterministic stub answers instead
(see ``offline_stub.py``).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from pe_rag import offline_stub
from pe_rag.config import LLM_CACHE_DIR, Settings, get_settings


@dataclass
class ToolCall:
    """A request by the model to run one tool with JSON arguments."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatResult:
    """The answer of one chat call and where it came from."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    source: str = "live"  # "live", "cache" or "stub"
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


_NOTICES: set[str] = set()

# Reasoning efforts from none to most, as the Chat Completions interface names them.
_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Parameters a request works without: the client leaves one out when it is rejected.
_OPTIONAL = ("temperature", "seed")
_SECRET = re.compile(r"\bsk-[A-Za-z0-9_*.\-]{6,}")


@dataclass
class _Adaptation:
    """What the client has learnt about one endpoint and model in this session."""

    limit_name: str = "max_completion_tokens"  # the current name of the token limit
    dropped: set[str] = field(default_factory=set)  # optional parameters left out
    effort: str | None = None  # replaces the configured reasoning effort once rejected
    efforts_tried: set[str] = field(default_factory=set)
    effort_with_tools: str | None = None  # the effort this model needs for tool calls
    min_budget: int = 0  # raised once if a reasoning model needs room for hidden tokens


@dataclass
class Usage:
    """Live requests and tokens of this session, the basis of the cost estimate."""

    chat_requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    embedding_requests: int = 0
    embedding_tokens: int = 0


# One entry per endpoint and model, shared by every client in the session, so that
# each adaptation costs one extra request per session and not one per call.
_ADAPTED: dict[tuple[str, str], _Adaptation] = {}
_USAGE = Usage()


def _notice(key: str, text: str) -> None:
    """Print a short note once per session when the client adapts a request."""
    if key not in _NOTICES:
        _NOTICES.add(key)
        print(f"Note: {text}")


def adaptations() -> list[str]:
    """Return the request adaptations made so far in this session.

    The compatibility report uses this list: ``temperature`` and ``seed`` mean that the model
    does not accept that parameter, ``reasoning_effort`` that the configured effort was
    replaced or left out, ``tools_effort`` that tool calls need the effort ``none``,
    ``max_tokens`` that the model needs a larger token budget for hidden reasoning, and
    ``token_limit`` that the endpoint expects the older parameter ``max_tokens``
    instead of ``max_completion_tokens``.
    """
    return sorted(_NOTICES)


def usage() -> Usage:
    """Return a copy of the live usage of this session."""
    return replace(_USAGE)


def reset_usage() -> None:
    """Start counting the live usage again from zero."""
    global _USAGE
    _USAGE = Usage()


def usage_summary(settings: Settings | None = None) -> str:
    """Summarise the live requests of this session and estimate their cost.

    Only requests that the endpoint answered are counted; answers from the cache or the
    offline stand-in cost nothing. The estimate uses the list prices of the settings
    (``LLM_PRICE_INPUT_PER_1M`` and its neighbours) and is not an invoice.

    Args:
        settings: Settings with the prices; read from the environment if omitted.

    Returns:
        Two or three lines of text.
    """
    s = settings or get_settings()
    u = _USAGE
    if not (u.chat_requests or u.embedding_requests):
        return "No live request in this session, so nothing was billed."
    lines = [
        f"Live requests in this session: {u.chat_requests} chat, {u.embedding_requests} embedding",
        f"Tokens: {u.prompt_tokens:,} in, {u.completion_tokens:,} out, "
        f"{u.embedding_tokens:,} embedded",
    ]
    if s.price_input or s.price_output or s.price_embedding:
        cost = (
            u.prompt_tokens * s.price_input
            + u.completion_tokens * s.price_output
            + u.embedding_tokens * s.price_embedding
        ) / 1_000_000
        lines.append(f"Estimated cost at the list prices of the settings: {cost:.4f} USD")
    return "\n".join(lines)


def scrub(text: str) -> str:
    """Remove anything that looks like an API key from a text before it is printed."""
    return _SECRET.sub("sk-[removed]", text)


def _root_cause(exc: BaseException) -> BaseException:
    """Follow the chain of an error back to the error that started it.

    The client reports every network problem as a connection error; the error behind it
    says what happened, for example a name that could not be resolved or a timeout.
    """
    seen = exc
    for _ in range(10):  # chains are short; the limit guards against a cycle
        earlier = seen.__cause__ or (None if seen.__suppress_context__ else seen.__context__)
        if earlier is None:
            break
        seen = earlier
    return seen


def _malformed_key(exc: BaseException) -> bool:
    """Return True if a request failed because the key holds a character it cannot send."""
    cause = _root_cause(exc)
    return isinstance(cause, UnicodeEncodeError) or "Illegal header value" in str(cause)


def explain_error(exc: Exception, settings: Settings | None = None) -> str:
    """Translate an error of the endpoint into one plain sentence and what to do.

    Args:
        exc: The exception raised by a request.
        settings: Settings to name the model and endpoint; read if omitted.

    Returns:
        A sentence that is safe to print: it never repeats the API key.
    """
    s = settings or get_settings()
    kind = type(exc).__name__
    status = getattr(exc, "status_code", None)
    text = scrub(str(exc))
    if _malformed_key(exc):
        return (
            "The API key contains a character that a request cannot carry, often a dash "
            "or a quotation mark that a word processor changed. Copy the key again from "
            "its source into the secret."
        )
    if kind == "AuthenticationError" or status == 401:
        return (
            "The endpoint did not accept the API key (401). Check that the key is "
            "complete, has no spaces around it and belongs to this endpoint."
        )
    if kind == "PermissionDeniedError" or status == 403:
        return (
            f"The key may not use the model {s.llm_model} (403). The project of the "
            "key needs access to this model."
        )
    if kind == "NotFoundError" or status == 404:
        return (
            f"The endpoint does not know the model {s.llm_model!r} (404). Check "
            "LLM_MODEL and LLM_BASE_URL in the settings."
        )
    if kind == "RateLimitError" or status == 429:
        if "quota" in text.lower() or "billing" in text.lower():
            return "The budget of the key is used up (429). Tell the instructor."
        return (
            "Too many requests at the same time (429). Wait half a minute and run the cell again."
        )
    if kind in ("APIConnectionError", "APITimeoutError"):
        cause = _root_cause(exc)
        if cause is not exc:
            detail = scrub(f"{type(cause).__name__}: {cause}".strip().rstrip(":"))[:160]
        else:
            detail = "no answer in time" if kind == "APITimeoutError" else kind
        return (
            f"No connection to {s.llm_base_url} ({detail}). Check the network; a "
            "company network may block this address."
        )
    if isinstance(status, int) and status >= 500:
        return f"The endpoint reported an internal error ({status}). Run the cell again."
    return f"{kind}: {text[:300]}"


def check_endpoint(settings: Settings | None = None) -> tuple[str, str]:
    """Ask the endpoint for the entry of the model: can it be reached, is the key accepted?

    The question costs nothing: it reads one entry of the model list.

    Args:
        settings: Settings to check; read from the environment if omitted.

    Returns:
        Two empty strings if all is well or the endpoint cannot say. Otherwise the kind of
        problem, ``"key"`` or ``"connection"``, and one plain sentence on what is wrong.
    """
    s = settings or get_settings()
    try:
        # One short attempt: the answer decides how the session starts.
        client = LLMClient(s)._openai().with_options(max_retries=1, timeout=min(15.0, s.timeout_s))
        client.models.retrieve(s.llm_model)
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        # Only a clear "no" counts. An endpoint without a model list answers 404 or 405
        # for every model, and that says nothing about the key.
        if status in (401, 403) or _malformed_key(exc):
            return "key", explain_error(exc, s)
        if type(exc).__name__ in ("APIConnectionError", "APITimeoutError"):
            return "connection", explain_error(exc, s)
    return "", ""


def _blamed(exc: Exception, kwargs: dict[str, Any]) -> str | None:
    """Return the request parameter that an error blames, if the client sent it."""
    param = getattr(exc, "param", None)
    if isinstance(param, str) and param in kwargs:
        return param
    text = str(exc)
    sent = [name for name in kwargs if name not in ("model", "messages")]
    for name in sent:  # a name in quotes is the clearest sign
        if f"'{name}'" in text or f'"{name}"' in text or f"`{name}`" in text:
            return name
    return next((name for name in sent if re.search(rf"\b{name}\b", text)), None)


def _other_effort(adapted: _Adaptation, rejected: str, error: str) -> str | None:
    """Choose another reasoning effort after the endpoint rejected one.

    The error message usually lists the values the model supports; the client takes the
    lowest of them. Without such a list it tries the next higher effort once.
    """
    adapted.efforts_tried.add(rejected)
    listed = [e for e in _EFFORTS if re.search(rf"['\"`]{e}['\"`]", error)]
    if not listed and rejected in _EFFORTS[:2]:
        listed = [_EFFORTS[_EFFORTS.index(rejected) + 1]]
    return next((e for e in listed if e not in adapted.efforts_tried), None)


def _adapt(adapted: _Adaptation, exc: Exception, kwargs: dict[str, Any]) -> bool:
    """Change a rejected parameter for this and every later request.

    Args:
        adapted: What is known about the endpoint; updated in place.
        exc: The error of the rejected request.
        kwargs: The request arguments; changed in place.

    Returns:
        False if the error names no parameter that the client can change.
    """
    error = str(exc)
    name = adapted.limit_name
    if name in error and name in kwargs:
        other = "max_tokens" if name == "max_completion_tokens" else "max_completion_tokens"
        kwargs[other] = kwargs.pop(name)
        adapted.limit_name = other
        _notice("token_limit", f"the endpoint rejects {name}, so the client sends {other}.")
        return True
    # Some reasoning models call tools through this interface only without reasoning.
    effort = kwargs.get("reasoning_effort")
    reasoning_named = re.search(r"reasoning[_ ]effort|reasoning", error, re.IGNORECASE)
    if (
        "tools" in kwargs
        and reasoning_named
        and effort != "none"
        and "none" not in (adapted.efforts_tried)
    ):
        kwargs["reasoning_effort"] = adapted.effort_with_tools = "none"
        _notice(
            "tools_effort",
            "this model calls tools only without reasoning, so requests with tools "
            "send the reasoning effort 'none'.",
        )
        return True
    blamed = _blamed(exc, kwargs)
    if blamed == "reasoning_effort":
        new = _other_effort(adapted, str(effort), error)
        if new:
            kwargs["reasoning_effort"] = adapted.effort = new
            text = f"the client uses '{new}' instead."
        else:
            kwargs.pop("reasoning_effort")
            adapted.dropped.add("reasoning_effort")
            text = "the client leaves the setting out and the model uses its default."
        _notice("reasoning_effort", f"the model rejects the reasoning effort '{effort}'; {text}")
        return True
    if blamed in _OPTIONAL:
        kwargs.pop(blamed)
        adapted.dropped.add(blamed)
        _notice(
            blamed,
            f"the model does not accept the parameter {blamed}, so the client leaves it "
            "out and the model uses its own default.",
        )
        return True
    return False


def cache_key(payload: dict[str, Any]) -> str:
    """Return a stable hash of a request, used as the file name in the cache.

    The model name is not part of the key, so a recording made with one model
    can be replayed offline whatever ``LLM_MODEL`` is set to.

    Args:
        payload: The request (messages and parameters) as a dictionary.

    Returns:
        A 32-character hexadecimal string.
    """
    keyed = {k: v for k, v in payload.items() if k != "model"}
    raw = json.dumps(keyed, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class LLMClient:
    """Send chat requests to the configured endpoint, the cache or the stub."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Create the client; no network connection is opened yet.

        Args:
            settings: Settings to use; read from the environment if omitted.
        """
        self.settings = settings or get_settings()
        self._client: Any = None
        self._embedding_client: Any = None

    @property
    def mode(self) -> str:
        """Return ``"offline"`` or ``"live"``."""
        return "offline" if self.settings.offline else "live"

    def _openai(self) -> Any:
        """Create the OpenAI-compatible client on first use."""
        if self._client is None:
            from openai import OpenAI

            if not self.settings.has_endpoint:
                raise RuntimeError(
                    "No LLM endpoint configured. Set LLM_BASE_URL, LLM_API_KEY and "
                    "LLM_MODEL in .env, or set TRAINING_OFFLINE=1 to work offline."
                )
            self._client = OpenAI(
                base_url=self.settings.llm_base_url,
                api_key=self.settings.llm_api_key or "not-needed",
                timeout=self.settings.timeout_s,
                # The whole room shares one key: when the endpoint asks to slow down,
                # the client waits and repeats the request up to four times.
                max_retries=4,
            )
        return self._client

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 700,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        seed: int | None = None,
    ) -> ChatResult:
        """Send one chat request and return the answer.

        Args:
            messages: The conversation in OpenAI format (role and content).
            temperature: Sampling temperature; 0 gives the most repeatable output.
            max_tokens: Upper limit for the length of the answer.
            response_format: Optional JSON schema for structured output.
            tools: Optional tool definitions for tool calling.
            seed: Optional seed; some servers use it for repeatable sampling.

        Returns:
            A ``ChatResult`` whose ``source`` says whether it came from the live
            endpoint, the cache or the offline stub.
        """
        payload = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": response_format,
            "tools": tools,
            "seed": seed,
        }
        key = cache_key(payload)
        if self.settings.offline:
            return self._from_cache(key) or self._stub(payload)
        try:
            result = self._live(payload)
        except Exception as exc:  # only a network failure falls back to cache or stub
            if type(exc).__name__ not in ("APIConnectionError", "APITimeoutError"):
                raise
            print(f"Network problem ({type(exc).__name__}): using cache or stub.")
            return self._from_cache(key) or self._stub(payload)
        if self.settings.record:
            self._save(key, payload, result)
        return result

    def _request(self, payload: dict[str, Any], adapted: _Adaptation) -> dict[str, Any]:
        """Build the arguments of one request from what the endpoint is known to accept."""
        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": payload["messages"],
            adapted.limit_name: max(payload["max_tokens"], adapted.min_budget),
        }
        for name in _OPTIONAL:
            if payload[name] is not None and name not in adapted.dropped:
                kwargs[name] = payload[name]
        for name in ("response_format", "tools"):
            if payload[name] is not None:
                kwargs[name] = payload[name]
        effort = adapted.effort or self.settings.reasoning_effort
        if payload["tools"] is not None and adapted.effort_with_tools:
            effort = adapted.effort_with_tools
        if effort and "reasoning_effort" not in adapted.dropped:
            kwargs["reasoning_effort"] = effort
        return kwargs

    def _live(self, payload: dict[str, Any]) -> ChatResult:
        adapted = _ADAPTED.setdefault(
            (self.settings.llm_base_url, self.settings.llm_model), _Adaptation()
        )
        kwargs = self._request(payload, adapted)
        start = time.perf_counter()
        response = None
        # An endpoint may reject a parameter, and a reasoning model may spend the whole
        # budget on hidden reasoning. The client adapts once and keeps the change for
        # every later request, so each adaptation costs one extra request per session.
        for _ in range(6):
            try:
                response = self._openai().chat.completions.create(**kwargs)
            except Exception as exc:
                if not _adapt(adapted, exc, kwargs):
                    raise
                continue
            choice = response.choices[0]
            empty = not choice.message.content and not choice.message.tool_calls
            if empty and choice.finish_reason == "length" and adapted.min_budget < 4000:
                adapted.min_budget = 4000
                kwargs[adapted.limit_name] = max(kwargs[adapted.limit_name], 4000)
                _notice(
                    "max_tokens",
                    "the answer was empty at the token limit; the budget was raised to 4000 "
                    "tokens to leave room for hidden reasoning.",
                )
                response = None
                continue
            break
        if response is None:
            raise RuntimeError("The endpoint rejected the request six times.")
        message = response.choices[0].message
        calls = []
        for tc in message.tool_calls or []:
            try:
                arguments = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {"_invalid_json": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, arguments))
        usage = response.usage
        if not message.content and not calls and response.choices[0].finish_reason == "length":
            print(
                "Note: the answer is empty because the model reached its token limit "
                "(finish_reason 'length'). Reasoning models spend hidden tokens first: "
                "raise max_tokens or choose a model with low or no reasoning effort."
            )
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        _USAGE.chat_requests += 1
        _USAGE.prompt_tokens += prompt_tokens
        _USAGE.completion_tokens += completion_tokens
        return ChatResult(
            text=message.content or "",
            tool_calls=calls,
            source="live",
            model=response.model or self.settings.llm_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_s=time.perf_counter() - start,
        )

    def _from_cache(self, key: str) -> ChatResult | None:
        path = LLM_CACHE_DIR / f"{key}.json"
        if not path.exists():
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        result = record["response"]
        calls = [ToolCall(**c) for c in result.pop("tool_calls", [])]
        result["source"] = "cache"
        return ChatResult(tool_calls=calls, **result)

    def _save(self, key: str, payload: dict[str, Any], result: ChatResult) -> None:
        LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        record = {"request": payload, "response": asdict(result)}
        path = LLM_CACHE_DIR / f"{key}.json"
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False), "utf-8")

    def _stub(self, payload: dict[str, Any]) -> ChatResult:
        start = time.perf_counter()
        answer = offline_stub.respond(payload)
        calls = [ToolCall(c["id"], c["name"], c["arguments"]) for c in answer["tool_calls"]]
        # A model is billed for the name and the arguments of a tool call it writes, too.
        written = [{"name": c.name, "arguments": c.arguments} for c in calls]
        return ChatResult(
            text=answer["text"],
            tool_calls=calls,
            source="stub",
            model="offline-stub",
            prompt_tokens=offline_stub.count_tokens(payload["messages"]),
            completion_tokens=offline_stub.count_tokens(answer["text"] or written),
            latency_s=time.perf_counter() - start,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with the remote embedding model (live mode only).

        Args:
            texts: The texts to embed.

        Returns:
            One vector per text, in the order of the texts.
        """
        if self.settings.offline:
            raise RuntimeError("Remote embeddings are not available offline.")
        if self._embedding_client is None:
            from openai import OpenAI

            self._embedding_client = OpenAI(
                base_url=self.settings.embedding_base_url,
                api_key=self.settings.llm_api_key or "not-needed",
                timeout=self.settings.timeout_s,
                max_retries=4,
            )
        # The interface rejects an empty text, so an empty text is sent as one space.
        response = self._embedding_client.embeddings.create(
            model=self.settings.embedding_model, input=[text or " " for text in texts]
        )
        _USAGE.embedding_requests += 1
        _USAGE.embedding_tokens += getattr(response.usage, "total_tokens", 0) or 0
        ordered = sorted(response.data, key=lambda item: item.index)
        return [item.embedding for item in ordered]


# Structured output (step W1.3): the fields of a deviation record, each with its JSON type
# and, for the model, a description or the list of allowed values.
DEVIATION_FIELDS: dict[str, dict[str, Any]] = {
    "lot_id": {"type": "string", "description": "Lot ID such as L2604-022"},
    "product": {"type": "string", "description": "Product family"},
    "defect": {"type": "string", "description": "Observed defect in a few words"},
    "affected_units": {"type": "integer", "description": "Number of affected modules"},
    "severity": {"type": "string", "enum": ["minor", "major"]},
}


def json_schema_format(name: str, fields: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Wrap field definitions into the response format of the Chat Completions interface.

    The model then has to answer with a JSON object that has exactly these fields:
    ``strict`` asks the endpoint to keep to the schema, ``required`` names every field and
    ``additionalProperties: False`` allows no other. The schema fixes the format, not the
    content, so code still has to check the values.

    Args:
        name: Name of the schema, for example ``"deviation_record"``.
        fields: Field names, each with its JSON type and a description for the model.

    Returns:
        The ``response_format`` argument of ``LLMClient.chat``.
    """
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": fields,
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }
