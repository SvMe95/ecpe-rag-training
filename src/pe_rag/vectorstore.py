"""A minimal in-process vector store: a matrix of vectors plus metadata.

Search is exact: the query vector is compared with every chunk vector. For a
few thousand chunks this takes milliseconds. Production systems with millions
of chunks use approximate nearest-neighbour indexes such as HNSW instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pe_rag.chunking import Chunk


@dataclass
class SearchHit:
    """One retrieved chunk with its score and rank."""

    chunk: Chunk
    score: float
    rank: int
    method: str

    @property
    def doc_id(self) -> str:
        """Return the document ID of the chunk."""
        return self.chunk.doc_id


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


class VectorStore:
    """Store chunk vectors in memory and find the most similar ones."""

    def __init__(self, embedder: Any) -> None:
        """Create an empty store.

        Args:
            embedder: Object with ``embed(texts) -> np.ndarray``.
        """
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)

    def add(self, chunks: list[Chunk]) -> None:
        """Embed chunks and add them to the store."""
        if not chunks:
            return
        new = self.embedder.embed([c.text for c in chunks])
        self.vectors = new if self.vectors.size == 0 else np.vstack([self.vectors, new])
        self.chunks.extend(chunks)

    def search(
        self, query: str, k: int = 5, filters: dict[str, Any] | None = None
    ) -> list[SearchHit]:
        """Return the ``k`` chunks with the highest cosine similarity.

        Args:
            query: The question or search text.
            k: Number of results.
            filters: Optional metadata filters (see ``matches_filters``).

        Returns:
            Hits sorted from most to least similar.
        """
        if not self.chunks:
            return []
        query_vector = self.embedder.embed([query])[0]
        # Vectors are normalised, so the dot product equals the cosine similarity.
        scores = self.vectors @ query_vector
        allowed = [i for i, c in enumerate(self.chunks) if matches_filters(c.metadata, filters)]
        best = sorted(allowed, key=lambda i: -scores[i])[:k]
        return [
            SearchHit(self.chunks[i], float(scores[i]), rank, "dense")
            for rank, i in enumerate(best, start=1)
        ]

    def __len__(self) -> int:
        """Return the number of stored chunks."""
        return len(self.chunks)
