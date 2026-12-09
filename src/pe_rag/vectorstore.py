"""The vector store of the course: LangChain's ``InMemoryVectorStore``, plus metadata filters.

Search is exact: the query vector is compared with every chunk vector. For a few
thousand chunks this takes milliseconds. Production systems with millions of chunks use
approximate nearest-neighbour indexes such as HNSW in a vector database instead, which
LangChain offers behind the same interface.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from pe_rag.embeddings import get_embeddings


def matches_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """Check whether a chunk's metadata satisfies all filters.

    Supported filters: ``product`` (matches if the chunk's product list contains
    it or ``ALL``), ``current_only`` (True keeps current revisions only), and
    any other key for equality, or membership if the filter value is a list.

    Args:
        metadata: The chunk metadata.
        filters: The filters, or None for no filtering.

    Returns:
        True if the chunk passes every filter.
    """
    for key, wanted in (filters or {}).items():
        if wanted is None:
            continue
        if key == "product":
            products = metadata.get("products", [])
            if wanted not in products and "ALL" not in products:
                return False
        elif key == "current_only":
            if wanted and not metadata.get("is_current", True):
                return False
        elif isinstance(wanted, list | tuple | set):
            if metadata.get(key) not in wanted:
                return False
        elif metadata.get(key) != wanted:
            return False
    return True


def metadata_filter(filters: dict[str, Any] | None) -> Callable[[Document], bool] | None:
    """Turn a filter dictionary into the ``filter`` function of ``InMemoryVectorStore``.

    Args:
        filters: The filters, as for ``matches_filters``. None or empty: no filter.

    Returns:
        A function that keeps a chunk if its metadata passes, or None.
    """
    if not filters:
        return None
    return lambda doc: matches_filters(doc.metadata, filters)


def build_vector_store(
    chunks: list[Document], embeddings: Embeddings | None = None
) -> InMemoryVectorStore:
    """Embed the chunks and keep them in an ``InMemoryVectorStore``.

    Args:
        chunks: The chunks to index, each with an ID.
        embeddings: The embedding model. ``get_embeddings()`` if omitted.

    Returns:
        The store. ``similarity_search`` and ``as_retriever`` search it.
    """
    store = InMemoryVectorStore(embeddings or get_embeddings())
    store.add_documents(chunks)
    return store
