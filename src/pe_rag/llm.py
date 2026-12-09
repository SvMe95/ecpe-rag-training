"""The language model of the course as a LangChain chat model, and what its requests cost.

``get_chat_model`` returns a ``ChatOpenAI`` model with the settings of ``course.env``. The
class speaks the OpenAI-compatible Chat Completions interface. Cloud APIs and on-premises
inference servers (for example vLLM, llama.cpp or Ollama) offer this interface, so only
the settings change when you switch between them.

Every model that ``get_chat_model`` creates reports its requests and tokens to one counter,
and so do the embeddings of ``embeddings.get_embeddings``. The cost cell at the end of each
notebook reads that counter.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from langchain_core.callbacks import BaseCallbackHandler

from pe_rag.config import Settings, get_settings

if TYPE_CHECKING:
    from langchain_core.outputs import LLMResult
    from langchain_openai import ChatOpenAI

_SECRET = re.compile(r"\bsk-[A-Za-z0-9_*.\-]{6,}")


@dataclass
class Usage:
    """Requests and tokens of this session, the basis of the cost estimate."""

    chat_requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    embedding_requests: int = 0
    embedding_tokens: int = 0


_USAGE = Usage()
_USAGE_LOCK = threading.Lock()  # requests may run in several threads at once


class UsageCounter(BaseCallbackHandler):
    """Count the requests and tokens of every chat model of the course.

    LangChain calls ``on_llm_end`` after each answer of a model, also inside a chain or
    an agent. The answer carries the token counts that the endpoint reported.
    """

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Add the tokens of one answer to the counter of the session."""
        for generations in response.generations:
            tokens: dict[str, Any] = {}
            for generation in generations:
                message = getattr(generation, "message", None)
                tokens = getattr(message, "usage_metadata", None) or tokens
            with _USAGE_LOCK:
                _USAGE.chat_requests += 1
                _USAGE.prompt_tokens += int(tokens.get("input_tokens", 0) or 0)
                _USAGE.completion_tokens += int(tokens.get("output_tokens", 0) or 0)


USAGE_COUNTER = UsageCounter()


def record_embedding_request(tokens: int) -> None:
    """Count one request to the embedding model (called by ``embeddings.py``)."""
    with _USAGE_LOCK:
        _USAGE.embedding_requests += 1
        _USAGE.embedding_tokens += tokens


def connection_arguments(s: Settings) -> dict[str, Any]:
    """Return the arguments of ``ChatOpenAI`` that describe the endpoint of the settings."""
    if not s.has_endpoint:
        raise RuntimeError(
            "No LLM endpoint configured. Set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in .env."
        )
    arguments: dict[str, Any] = {
        "base_url": s.llm_base_url,
        "api_key": s.llm_api_key or "not-needed",
        "timeout": s.timeout_s,
        # The whole room shares one key: when the endpoint asks to slow down, the model
        # waits and repeats the request up to four times.
        "max_retries": 4,
        # Requests stay on the Chat Completions interface, which every OpenAI-compatible
        # server offers. Without this line, tool calls of some models use another one.
        "use_responses_api": False,
        # Keep the proxy of a company network (HTTPS_PROXY) in use.
        "http_socket_options": (),
    }
    if s.reasoning_effort:
        arguments["reasoning_effort"] = s.reasoning_effort
    return arguments


def get_chat_model(
    settings: Settings | None = None, *, temperature: float | None = 0.0, **options: Any
) -> ChatOpenAI:
    """Return the chat model of the settings as a LangChain ``ChatOpenAI`` model.

    Args:
        settings: Settings to use. Read from ``course.env`` and the environment if omitted.
        temperature: 0 gives the most repeatable output. None lets the model use its default.
        **options: Further arguments of ``ChatOpenAI``, for example ``max_tokens`` or
            ``callbacks`` such as a ``Tracer``.
    """
    from langchain_openai import ChatOpenAI

    s = settings or get_settings()
    # The counter of the session sees every request, besides the callbacks of the caller.
    callbacks = [USAGE_COUNTER, *(options.pop("callbacks", None) or [])]
    arguments = {"model": s.llm_model, "temperature": temperature, "callbacks": callbacks}
    # Endpoint, key, timeout and retries come from the settings. Options of the caller win.
    return ChatOpenAI(**(arguments | connection_arguments(s) | options))


def usage() -> Usage:
    """Return a copy of the usage of this session."""
    with _USAGE_LOCK:
        return replace(_USAGE)


def reset_usage() -> None:
    """Start counting the usage again from zero."""
    global _USAGE
    with _USAGE_LOCK:
        _USAGE = Usage()


def estimate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    embedding_tokens: int = 0,
    settings: Settings | None = None,
) -> float | None:
    """Estimate the cost of tokens in USD at the list prices of the settings (step W1.1).

    The cost cell at the end of every notebook uses the same prices, so both agree.

    Args:
        prompt_tokens: Input tokens of chat requests.
        completion_tokens: Output tokens of chat requests.
        embedding_tokens: Tokens sent to the embedding model.
        settings: Settings with the prices. Read from the environment if omitted.

    Returns:
        The estimate in USD, or None if the settings name no price.
    """
    s = settings or get_settings()
    if not (s.price_input or s.price_output or s.price_embedding):
        return None
    return (
        prompt_tokens * s.price_input
        + completion_tokens * s.price_output
        + embedding_tokens * s.price_embedding
    ) / 1_000_000


def usage_summary(settings: Settings | None = None) -> str:
    """Summarise the requests of this session and estimate their cost.

    Only requests that the endpoint answered are counted. The estimate uses the list
    prices of the settings (``LLM_PRICE_INPUT_PER_1M`` and its neighbours) and is not an
    invoice.

    Args:
        settings: Settings with the prices. Read from the environment if omitted.

    Returns:
        Two or three lines of text.
    """
    s = settings or get_settings()
    u = usage()
    if not (u.chat_requests or u.embedding_requests):
        return "No request in this session, so nothing was billed."
    lines = [
        f"Requests in this session: {u.chat_requests} chat, {u.embedding_requests} embedding",
        f"Tokens: {u.prompt_tokens:,} in, {u.completion_tokens:,} out, "
        f"{u.embedding_tokens:,} embedded",
    ]
    cost = estimate_cost(u.prompt_tokens, u.completion_tokens, u.embedding_tokens, s)
    if cost is not None:
        lines.append(f"Estimated cost at the list prices of the settings: {cost:.4f} USD")
    return "\n".join(lines)


def scrub(text: str) -> str:
    """Remove anything that looks like an API key from a text before it is printed."""
    return _SECRET.sub("sk-[removed]", text)


def _root_cause(exc: BaseException) -> BaseException:
    """Follow the chain of an error back to the error that started it.

    The client reports every network problem as a connection error. The error behind it
    says what happened, for example a name that could not be resolved or a timeout.
    """
    seen = exc
    for _ in range(10):  # chains are short. The limit guards against a cycle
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
        settings: Settings to name the model and endpoint. Read if omitted.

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
            f"No connection to {s.llm_base_url} ({detail}). Check the network. A "
            "company network may block this address."
        )
    if kind == "BadRequestError" or status == 400:
        body = getattr(exc, "body", None)
        message = scrub(str(body.get("message", text))) if isinstance(body, dict) else text
        return (
            f"The model {s.llm_model} rejected the request (400): {message[:220]} The settings "
            "in course.env fit the course model. For another model, set LLM_REASONING_EFFORT "
            "to a value that it accepts."
        )
    if isinstance(status, int) and status >= 500:
        return f"The endpoint reported an internal error ({status}). Run the cell again."
    return f"{kind}: {text[:300]}"


def check_endpoint(settings: Settings | None = None) -> tuple[str, str]:
    """Ask the endpoint for the entry of the model: can it be reached, is the key accepted?

    The question costs nothing: it reads one entry of the model list.

    Args:
        settings: Settings to check. Read from the environment if omitted.

    Returns:
        Two empty strings if all is well or the endpoint cannot say. Otherwise the kind of
        problem, ``"key"`` or ``"connection"``, and one plain sentence on what is wrong.
    """
    from openai import OpenAI

    s = settings or get_settings()
    try:
        # One short attempt: the answer decides how the session starts.
        client = OpenAI(
            base_url=s.llm_base_url,
            api_key=s.llm_api_key or "not-needed",
            timeout=min(15.0, s.timeout_s),
            max_retries=1,
        )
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


# Structured output (step W1.3): the fields of a deviation record, each with its JSON type
# and, for the model, a description or the list of allowed values.
DEVIATION_FIELDS: dict[str, dict[str, Any]] = {
    "lot_id": {"type": "string", "description": "Lot ID such as L2604-022"},
    "product": {"type": "string", "description": "Product family"},
    "defect": {"type": "string", "description": "Observed defect in a few words"},
    "affected_units": {"type": "integer", "description": "Number of affected modules"},
    "severity": {"type": "string", "enum": ["minor", "major"]},
}


def json_schema(name: str, fields: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build the JSON schema of a record for ``with_structured_output``.

    The model then has to answer with a JSON object that has exactly these fields:
    ``required`` names every field and ``additionalProperties: False`` allows no other.
    Called with ``strict=True``, ``with_structured_output`` asks the endpoint to keep to
    the schema. The schema fixes only the format, so code still has to check the values.

    Args:
        name: Name of the schema, for example ``"deviation_record"``. LangChain sends it
            as the name of the response format.
        fields: Field names, each with its JSON type and a description for the model.

    Returns:
        The schema, for ``model.with_structured_output(schema, method="json_schema",
        strict=True)``.
    """
    return {
        "title": name,
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }
