"""Turn texts into vectors: a remote embedding endpoint or a local ONNX model.

With an API key, the embedding model named in the settings answers through the
same endpoint as the language model (in the course: text-embedding-3-small with
1,536 dimensions). Without network access, the local model all-MiniLM-L6-v2
(384 dimensions) runs with ONNX Runtime on any laptop CPU. It is small and
fast, not the most accurate model available; the theory deck (T3) discusses how
to choose a model for production. Vectors of two models cannot be compared with
each other, so every model keeps its own cache file.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from pe_rag.config import INDEX_DIR, MODEL_DIR, Settings, get_settings


class Embedder(Protocol):
    """Anything with a ``name`` and an ``embed`` method can serve as embedder."""

    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised vector per text (shape: texts x dimensions)."""
        ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


class LocalOnnxEmbedder:
    """Sentence embeddings with a local ONNX model and mean pooling."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", max_length: int = 256) -> None:
        """Load the tokeniser and the ONNX model from ``data/cache/models``.

        Args:
            model_name: Folder name below ``data/cache/models``.
            max_length: Longer texts are truncated to this many tokens.
        """
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError(
                "The local embedding model needs the packages onnxruntime and tokenizers. "
                "On your own computer run 'uv sync'. In Google Colab the setup cell installs "
                "them when the session works offline: run it again."
            ) from exc

        folder = MODEL_DIR / model_name
        model_file, tokenizer_file = folder / "model.onnx", folder / "tokenizer.json"
        if not model_file.exists() or not tokenizer_file.exists():
            raise FileNotFoundError(
                f"Local embedding model not found in {folder}. "
                "Run: python -m pe_rag.download_models"
            )
        self.name = f"{model_name} (local ONNX)"
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_file), options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed texts in batches; returns L2-normalised float32 vectors."""
        out = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer.encode_batch(texts[start : start + batch_size])
            ids = np.array([e.ids for e in batch], dtype=np.int64)
            mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, feeds)[0]
            # Mean pooling: average the token vectors, ignoring padding tokens.
            weights = mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1, None)
            out.append(pooled.astype(np.float32))
        if not out:
            return np.zeros((0, 384), dtype=np.float32)
        return _normalise(np.vstack(out))


class ApiEmbedder:
    """Embeddings from the OpenAI-compatible endpoint (live mode only)."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Use the embedding model named in ``EMBEDDING_MODEL``.

        Args:
            settings: Settings to use; read from the environment if omitted.
        """
        from pe_rag.llm import LLMClient

        self.settings = settings or get_settings()
        self.client = LLMClient(self.settings)
        self.name = f"{self.settings.embedding_model} (API)"

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts through the API in batches of 64; returns normalised vectors."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 64):
            vectors += self.client.embed(texts[start : start + 64])
        if not vectors:
            return np.zeros((0, 0), dtype=np.float32)
        return _normalise(np.array(vectors, dtype=np.float32))


# The vectors of each cache file, shared by all embedders of one Python session. Two
# pipelines in one notebook then embed a text once, not once per pipeline.
_STORES: dict[Path, dict[str, np.ndarray]] = {}


class CachedEmbedder:
    """Wrap an embedder and keep its vectors, so that every text is embedded once.

    The vectors are kept in memory, shared by all embedders of the same model in this
    session, and in a file in ``data/cache/index``, which later sessions read.
    """

    def __init__(self, inner: Any) -> None:
        """Load earlier vectors of the same model from ``data/cache/index``.

        Args:
            inner: The embedder that computes vectors for new texts.
        """
        self.inner = inner
        self.name = inner.name
        slug = hashlib.sha1(inner.name.encode()).hexdigest()[:10]
        self.path: Path = INDEX_DIR / f"embeddings_{slug}.npz"
        if self.path not in _STORES:
            _STORES[self.path] = {}
            if self.path.exists():
                data = np.load(self.path)
                _STORES[self.path] = {k: data[k] for k in data.files}
        self._store = _STORES[self.path]

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return cached vectors and compute only the missing ones."""
        keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
        missing = sorted({k: t for k, t in zip(keys, texts, strict=True)}.items())
        missing = [(k, t) for k, t in missing if k not in self._store]
        if missing:
            vectors = self.inner.embed([t for _, t in missing])
            for (k, _), v in zip(missing, vectors, strict=True):
                self._store[k] = v
            INDEX_DIR.mkdir(parents=True, exist_ok=True)
            np.savez(self.path, **self._store)
        if not keys:
            # No texts: an empty matrix with the width of this model's vectors.
            width = next((len(v) for v in self._store.values()), 0)
            return np.zeros((0, width), dtype=np.float32)
        return np.vstack([self._store[k] for k in keys])


def get_embedder(prefer: str = "auto", settings: Settings | None = None) -> Any:
    """Choose the embedder: remote if configured and online, otherwise local.

    Args:
        prefer: ``auto``, ``local`` or ``api``.
        settings: Settings to use; read from the environment if omitted.

    Returns:
        An embedder wrapped in a disk cache.
    """
    s = settings or get_settings()
    use_api = prefer == "api" or (prefer == "auto" and bool(s.embedding_model) and not s.offline)
    inner: Any = ApiEmbedder(s) if use_api else LocalOnnxEmbedder(s.local_embedding_model)
    return CachedEmbedder(inner)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors (1 = same direction, 0 = unrelated)."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
