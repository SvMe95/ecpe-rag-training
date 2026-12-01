"""Tests for the vector cache that keeps every text from being embedded twice."""

import numpy as np

from pe_rag import embeddings
from pe_rag.embeddings import CachedEmbedder


class _CountingEmbedder:
    """Stands in for an embedding model and records the texts it was asked for."""

    name = "counting test model"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        return np.array([[float(len(text)), 1.0] for text in texts], dtype=np.float32)


def test_two_embedders_of_one_model_share_their_vectors(monkeypatch, tmp_path):
    monkeypatch.setattr(embeddings, "INDEX_DIR", tmp_path)
    first, second = CachedEmbedder(_CountingEmbedder()), CachedEmbedder(_CountingEmbedder())
    first.embed(["sinter pressure"])
    vectors = second.embed(["sinter pressure", "bond wire"])
    assert second.inner.calls == [["bond wire"]]  # the first text was not embedded again
    assert vectors.shape == (2, 2)


def test_a_later_session_reads_the_vectors_from_the_cache_file(monkeypatch, tmp_path):
    monkeypatch.setattr(embeddings, "INDEX_DIR", tmp_path)
    CachedEmbedder(_CountingEmbedder()).embed(["sinter pressure", "bond wire"])
    monkeypatch.setattr(embeddings, "_STORES", {})  # a new Python session starts empty
    later = CachedEmbedder(_CountingEmbedder())
    later.embed(["bond wire", "sinter pressure"])
    assert later.inner.calls == []
