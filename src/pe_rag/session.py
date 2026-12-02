"""Start a notebook session: find the API key, then decide between live and offline.

Every notebook calls ``start_session`` once, in its setup cell. Afterwards the session
is in one of two modes, and ``describe_settings`` says which:

* live: requests go to the endpoint of the settings, with the key of this session;
* offline: no request goes to the endpoint. Answers come from a deterministic stand-in
  and are labelled ``[OFFLINE STUB]``; texts are embedded with a small local model.

The session falls back to the offline mode when it has no key, when the endpoint does
not accept the key or when the endpoint cannot be reached. ``offline_reason`` keeps the
cause, and ``describe_settings`` prints it. Running the setup cell again decides anew,
so a corrected key takes effect without a restart.
"""

from __future__ import annotations

import os

from pe_rag.config import Settings, find_api_key, forget_api_key, get_settings, in_colab

OFFLINE_VARIABLE = "TRAINING_OFFLINE"
PLAN_B = "plan B: OFFLINE = True in the setup cell"
# True if this module switched the offline mode on; a later call may then switch it off.
_SET_BY_SESSION = False
# Why this module switched the offline mode on; empty while the session is live.
_REASON = ""


def offline_reason() -> str:
    """Return why the session start chose the offline mode; empty if it did not.

    The offline mode can also come from ``TRAINING_OFFLINE=1`` in the environment or in
    ``.env``, for example in the reference run of the notebooks. The session start did
    not choose it then, and this function returns an empty string.
    """
    return _REASON


def _go_offline(reason: str) -> Settings:
    global _SET_BY_SESSION, _REASON
    os.environ[OFFLINE_VARIABLE] = "1"
    _SET_BY_SESSION, _REASON = True, reason
    return get_settings()


def start_session(offline: bool = False, prompt: bool = True) -> Settings:
    """Prepare the session and return its settings.

    Args:
        offline: Plan B: work offline although a key exists, for example when the
            endpoint is unavailable.
        prompt: Ask for the key in a hidden input field if it is found nowhere else.

    Returns:
        The settings of the session; ``settings.offline`` tells the mode.
    """
    global _SET_BY_SESSION, _REASON
    if _SET_BY_SESSION:
        # An earlier run of the setup cell chose the offline mode: decide again.
        os.environ.pop(OFFLINE_VARIABLE, None)
        _SET_BY_SESSION, _REASON = False, ""
    settings = _go_offline(PLAN_B) if offline else get_settings()
    if not settings.offline:
        find_api_key(prompt=prompt)
        settings = get_settings()
        if not settings.can_call:
            print("No API key in this session: working offline with the stand-in.")
            settings = _go_offline("no API key, neither in the Colab secret nor in the input")
        elif not settings.is_local_endpoint:
            from pe_rag.llm import check_endpoint

            kind, problem = check_endpoint(settings)
            if kind == "key":
                print(problem)
                print("Until the key is corrected, this session works offline.")
                forget_api_key()
                settings = _go_offline(problem)
            elif kind == "connection":
                print(problem)
                print("This session works offline for now. Run this cell again to try once more.")
                settings = _go_offline(problem)
    if settings.offline and in_colab():
        from pe_rag.colab import install_local_model

        install_local_model()
    return settings
