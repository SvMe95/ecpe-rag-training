"""Turn texts into vectors with the embedding model of the settings.

The embedding model named in the settings answers through the same endpoint as the
language model (in the course: text-embedding-3-small with 1,536 dimensions). The
theory deck (T3) discusses how to choose a model for production.

``get_embeddings`` returns LangChain's ``OpenAIEmbeddings`` in a ``CacheBackedEmbeddings``:
every text is embedded once and kept in ``data/cache/index``, so a second index of the same
chunks costs no request. Vectors of two models cannot be compared with each other, so each
model keeps its own part of the cache.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from pe_rag.config import INDEX_DIR, Settings, get_settings
from pe_rag.llm import record_embedding_request

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings


class _CountedRequests:
    """Pass embedding requests on to the API and count their tokens for the cost cell.

    ``OpenAIEmbeddings`` returns the vectors only. The API also reports how many tokens it
    embedded, and this wrapper reads that number before the answer goes on.
    """

    def __init__(self, api: Any) -> None:
        self._api = api

    def create(self, **kwargs: Any) -> Any:
        response = self._api.create(**kwargs)
        usage = getattr(response, "usage", None)
        record_embedding_request(int(getattr(usage, "total_tokens", 0) or 0))
        return response


def embedding_model(s: Settings) -> Embeddings:
    """Return LangChain's ``OpenAIEmbeddings`` for the embedding model of the settings."""
    from langchain_openai import OpenAIEmbeddings

    if not s.embedding_model:
        raise RuntimeError(
            "No embedding model configured. Set EMBEDDING_MODEL in .env or use course.env."
        )
    model = OpenAIEmbeddings(
        model=s.embedding_model,
        base_url=s.embedding_base_url,
        api_key=s.llm_api_key or "not-needed",
        timeout=s.timeout_s,
        max_retries=4,
        # Send the texts as they are. Otherwise LangChain first counts their tokens, with a
        # tokenizer that it has to download, to cut texts beyond the input limit of the
        # model. The chunks of the course stay far below that limit.
        check_embedding_ctx_length=False,
    )
    # LangChain reports no token usage for embeddings, so the requests are counted on their
    # way to the API. The cost cell of every notebook reads this count.
    model.client = _CountedRequests(model.client)
    return model


def get_embeddings(settings: Settings | None = None, cached: bool = True) -> Embeddings:
    """Return the embedding model of the settings as LangChain embeddings.

    Args:
        settings: Settings to use. Read from ``course.env`` and the environment if omitted.
        cached: Keep every vector in ``data/cache/index`` and embed each text only once.

    Returns:
        Embeddings with ``embed_documents`` for chunks and ``embed_query`` for questions.
    """
    from langchain_classic.embeddings import CacheBackedEmbeddings
    from langchain_classic.storage import LocalFileStore

    s = settings or get_settings()
    model = embedding_model(s)
    if not cached:
        return model
    return CacheBackedEmbeddings.from_bytes_store(
        model,
        LocalFileStore(INDEX_DIR / "embeddings"),
        # One file per text, its name begins with the model name.
        namespace=re.sub(r"[^A-Za-z0-9._-]", "_", s.embedding_model) + "_",
        # Questions are cached too, so that a test set asked twice is embedded once.
        query_embedding_cache=True,
        key_encoder="sha256",
    )
