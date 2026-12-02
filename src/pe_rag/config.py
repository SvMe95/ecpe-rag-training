"""Paths and settings for the training package.

Settings come from three places, and the first one that names a value wins:

1. variables of the running process, set in a shell or in a notebook cell;
2. the file ``.env`` in the repository root, for your own endpoint and key
   (copy ``.env.example``; the file is git-ignored and never leaves your computer);
3. the file ``course.env``, which names the models of the course and holds no secret.

``course.env`` only applies when the first two name no endpoint of their own, so a
company endpoint in ``.env`` is never mixed with the models of the course. Keeping every
setting in one place means that the same code runs against a cloud API, an on-premises
inference server, or fully offline.
"""

from __future__ import annotations

import getpass
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import dotenv_values

# pathlib builds paths that work on Windows, macOS and Linux alike.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
COURSE_ENV_PATH = PROJECT_ROOT / "course.env"
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.csv"
EVAL_DIR = DATA_DIR / "eval"
DB_PATH = DATA_DIR / "production.sqlite"
CACHE_DIR = DATA_DIR / "cache"
LLM_CACHE_DIR = CACHE_DIR / "llm"
MODEL_DIR = CACHE_DIR / "models"
INDEX_DIR = CACHE_DIR / "index"
QA_DIR = PROJECT_ROOT / "qa"

# The date the course data refers to: revisions valid on this date are "current".
COURSE_DATE = "2026-11-25"

# The name of the key, as a variable, in .env and as a secret in Google Colab.
KEY_NAME = "LLM_API_KEY"

_TRUE_VALUES = {"1", "true", "yes", "on"}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"}
# Where the key of this session came from; never the key itself.
_KEY_SOURCE = ""


@dataclass(frozen=True)
class Settings:
    """All runtime settings in one object (read once, then passed around)."""

    llm_base_url: str
    llm_api_key: str
    llm_model: str
    embedding_model: str
    embedding_base_url: str
    local_embedding_model: str
    offline: bool
    record: bool
    timeout_s: float
    # Reasoning models think before they answer; "none" switches that off (see llm.py).
    reasoning_effort: str = ""
    # List prices in USD per one million tokens, for the cost estimate; 0 = unknown.
    price_input: float = 0.0
    price_output: float = 0.0
    price_embedding: float = 0.0
    # Which file supplied the endpoint: "environment", ".env", "course.env" or "".
    origin: str = ""

    @property
    def has_endpoint(self) -> bool:
        """Return True if an LLM endpoint and a model name are configured."""
        return bool(self.llm_base_url and self.llm_model)

    @property
    def is_local_endpoint(self) -> bool:
        """Return True if the endpoint runs on this computer and so needs no key."""
        return (urlparse(self.llm_base_url).hostname or "") in _LOCAL_HOSTS

    @property
    def can_call(self) -> bool:
        """Return True if a live request is possible: an endpoint and, if remote, a key."""
        return self.has_endpoint and (bool(self.llm_api_key) or self.is_local_endpoint)


def _file_values(path: Path) -> dict[str, str]:
    """Read one settings file; a missing file and empty values count as "not set"."""
    if not path.exists():
        return {}
    return {k: v.strip() for k, v in dotenv_values(path).items() if v and v.strip()}


def _layers() -> tuple[dict[str, str], str]:
    """Merge the three sources of settings and say which one named the endpoint.

    Returns:
        The merged values and the origin of ``LLM_BASE_URL``.
    """
    process = {k: v.strip() for k, v in os.environ.items() if v.strip()}
    own = _file_values(ENV_PATH)
    # A variable set in the shell or in a notebook cell wins over .env.
    merged = {**own, **process}
    if "LLM_BASE_URL" in process:
        return merged, "environment"
    if "LLM_BASE_URL" in own:
        return merged, ".env"
    course = _file_values(COURSE_ENV_PATH)
    if "LLM_BASE_URL" in course:
        # No endpoint of your own: the course settings fill every gap.
        return {**course, **merged}, "course.env"
    return merged, ""


def _number(values: dict[str, str], name: str, default: float) -> float:
    try:
        return float(values.get(name, default))
    except ValueError:
        return default


def get_settings() -> Settings:
    """Read the settings from the environment, ``.env`` and ``course.env``.

    Returns:
        A frozen ``Settings`` object.
    """
    values, origin = _layers()
    base_url = values.get("LLM_BASE_URL", "")
    return Settings(
        llm_base_url=base_url,
        llm_api_key=_clean_key(values.get(KEY_NAME, "")),
        llm_model=values.get("LLM_MODEL", ""),
        embedding_model=values.get("EMBEDDING_MODEL", ""),
        embedding_base_url=values.get("EMBEDDING_BASE_URL", base_url),
        local_embedding_model=values.get("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        offline=values.get("TRAINING_OFFLINE", "0").lower() in _TRUE_VALUES,
        record=values.get("TRAINING_RECORD", "0").lower() in _TRUE_VALUES,
        timeout_s=_number(values, "LLM_TIMEOUT_S", 60.0),
        reasoning_effort=values.get("LLM_REASONING_EFFORT", "").lower(),
        price_input=_number(values, "LLM_PRICE_INPUT_PER_1M", 0.0),
        price_output=_number(values, "LLM_PRICE_OUTPUT_PER_1M", 0.0),
        price_embedding=_number(values, "EMBEDDING_PRICE_PER_1M", 0.0),
        origin=origin,
    )


# Characters that a copy from a web page, an e-mail or a document can hide in a key.
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))


def _clean_key(key: str) -> str:
    """Remove what a copy and paste often adds to a key.

    A key consists of letters, digits, ``-`` and ``_`` only. Spaces, line breaks,
    quotes and invisible characters come from the copy, and a request with them fails
    before it reaches the provider.
    """
    return "".join(key.translate(_INVISIBLE).split()).strip("\"'")


def in_colab() -> bool:
    """Return True if this code runs in a Google Colab runtime."""
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def _colab_secret() -> str:
    """Read the Colab secret named ``LLM_API_KEY``; empty if there is none."""
    try:
        from google.colab import userdata

        return _clean_key(userdata.get(KEY_NAME) or "")
    except Exception:
        # No Colab, no secret of this name, or the notebook was not given access to it.
        return ""


def find_api_key(prompt: bool = True) -> str:
    """Make the API key available to this session without writing it to any file.

    The function looks in three places and stops at the first hit: the settings (a
    variable of the process, or ``.env``), the Colab secret ``LLM_API_KEY``, and a hidden
    input field. A key found in the last two places is kept in the memory of the running
    kernel only: it is not printed, not stored in the notebook and gone when the session
    ends. In the offline mode and with a local endpoint, no key is needed.

    Args:
        prompt: Ask in a hidden input field if no key is found elsewhere.

    Returns:
        Where the key came from, or an empty string if the session has no key.
    """
    global _KEY_SOURCE
    settings = get_settings()
    if settings.llm_api_key:
        _KEY_SOURCE = _KEY_SOURCE or "the settings"
        return _KEY_SOURCE
    if settings.offline or not settings.has_endpoint or settings.is_local_endpoint:
        return ""
    key, source = _colab_secret(), f"the Colab secret {KEY_NAME}"
    if not key and prompt:
        question = (
            f"API key for {settings.llm_base_url} (the input stays hidden; "
            "press Enter without a key to work offline): "
        )
        try:
            key, source = _clean_key(getpass.getpass(question)), "the hidden input field"
        except Exception:
            # No input is possible here, for example when a notebook runs unattended.
            key = ""
    if not key:
        return ""
    os.environ[KEY_NAME] = key
    _KEY_SOURCE = source
    return source


def forget_api_key() -> None:
    """Remove a key that this session read from the Colab secret or the input field.

    A key from ``.env`` or from the shell stays where it is: only its owner changes it.
    """
    global _KEY_SOURCE
    if _KEY_SOURCE and _KEY_SOURCE != "the settings":
        os.environ.pop(KEY_NAME, None)
    _KEY_SOURCE = ""


def describe_settings(settings: Settings | None = None) -> str:
    """Return a short, secret-free summary of the active configuration.

    Args:
        settings: The settings to describe; read from the environment if omitted.

    Returns:
        Several lines of text that are safe to print: the API key never appears.
    """
    s = settings or get_settings()
    unused = " (not used offline)" if s.offline else ""
    if s.llm_api_key:
        key = f"set, from {_KEY_SOURCE}" if _KEY_SOURCE else "set"
    else:
        key = "not needed for a local endpoint" if s.is_local_endpoint else "not set"
    model = s.llm_model or "(not configured)"
    if s.llm_model and s.reasoning_effort:
        model += f", reasoning effort {s.reasoning_effort}"
    if s.embedding_model and not s.offline:
        embedding = f"{s.embedding_model} (API)"
    elif s.embedding_model:
        embedding = f"{s.local_embedding_model} (local; {s.embedding_model} needs the API)"
    else:
        embedding = f"{s.local_embedding_model} (local)"
    mode = "OFFLINE: answers come from the stand-in, no request leaves this computer"
    lines = [
        f"Mode:            {mode if s.offline else 'live'}",
        f"LLM endpoint:    {s.llm_base_url or '(not configured)'}{unused}",
        f"LLM model:       {model}{unused if s.llm_model else ''}",
        f"API key:         {key}",
        f"Embedding model: {embedding}",
        f"Settings from:   {s.origin or '(no endpoint configured)'}",
    ]
    from pe_rag.session import offline_reason  # late import: session imports this module

    if s.offline and offline_reason():
        lines.insert(1, f"Why offline:     {offline_reason()}")
    return "\n".join(lines)
