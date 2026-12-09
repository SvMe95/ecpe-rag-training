"""Start a notebook session: find the API key and check that the endpoint accepts it.

Every notebook calls ``start_session`` once, in its setup cell. The function looks for the
key (``find_api_key``) and checks it once with a request that costs nothing. A missing key,
a key the endpoint rejects or an endpoint that cannot be reached stops the setup cell with a
message that says what to do. Running the setup cell again checks anew, so a corrected key
takes effect without a restart.
"""

from __future__ import annotations

from pe_rag.config import KEY_NAME, Settings, find_api_key, forget_api_key, get_settings


class SessionError(RuntimeError):
    """The session cannot reach the language model. The message says why and what to do."""


def start_session(prompt: bool = True) -> Settings:
    """Prepare the session and return its settings.

    Args:
        prompt: Ask for the key in a hidden input field if it is found nowhere else.

    Returns:
        The settings of the session.

    Raises:
        SessionError: If the session has no key, the endpoint rejects the key or the
            endpoint cannot be reached.
    """
    find_api_key(prompt=prompt)
    settings = get_settings()
    if not settings.can_call:
        raise SessionError(
            f"No API key in this session. Create the Colab secret {KEY_NAME} with notebook access "
            "(the README shows how) or enter the key when asked, then run this cell again."
        )
    if not settings.is_local_endpoint:
        from pe_rag.llm import check_endpoint

        kind, problem = check_endpoint(settings)
        if kind == "key":
            forget_api_key()
            raise SessionError(f"{problem} Correct the key, then run this cell again.")
        if kind == "connection":
            raise SessionError(f"{problem} Run this cell again in a moment.")
    return settings
