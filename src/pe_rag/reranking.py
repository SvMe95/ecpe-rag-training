"""Reranking: score the top candidates again with a more precise model.

A cross-encoder reads the question and one chunk together and outputs a
relevance score. It is slower than the first retrieval step, so it only sees
the top 20 or so candidates. If the cross-encoder model is not downloaded, a
transparent lexical fallback is used and its name says so.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from pe_rag.config import MODEL_DIR
from pe_rag.retrieval import tokenize
from pe_rag.vectorstore import SearchHit

CROSS_ENCODER_NAME = "ms-marco-MiniLM-L6-v2"


class CrossEncoderReranker:
    """Cross-encoder reranker running locally with ONNX Runtime."""

    def __init__(self, model_name: str = CROSS_ENCODER_NAME, max_length: int = 384) -> None:
        """Load the cross-encoder from ``data/cache/models``.

        Args:
            model_name: Folder name below ``data/cache/models``.
            max_length: Token limit for question plus chunk.
        """
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = MODEL_DIR / model_name
        if not (folder / "model.onnx").exists():
            raise FileNotFoundError(f"cross-encoder not found in {folder}")
        self.name = f"{model_name} cross-encoder (local ONNX)"
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding()
        self.session = ort.InferenceSession(
            str(folder / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

    def scores(self, query: str, texts: list[str]) -> np.ndarray:
        """Relevance score for each (query, text) pair; higher is better."""
        batch = self.tokenizer.encode_batch([(query, t) for t in texts])
        feeds = {
            "input_ids": np.array([e.ids for e in batch], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in batch], dtype=np.int64),
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array([e.type_ids for e in batch], dtype=np.int64)
        return np.asarray(self.session.run(None, feeds)[0]).reshape(-1)


class LexicalReranker:
    """Fallback reranker: exact identifiers and term coverage, no model needed.

    It rewards chunks that contain the product codes, revision letters and
    numbers of the question, and the share of question terms they cover. It is
    a teaching fallback, not a substitute for a cross-encoder.
    """

    name = "lexical fallback reranker (no model)"
    rank_weight = 1.0

    def scores(self, query: str, texts: list[str]) -> np.ndarray:
        """Score each text by term coverage and exact identifier matches.

        The texts arrive in first-stage order. Word counts alone are a weak
        signal, so a small prior (``rank_weight``) keeps that order unless the
        lexical evidence is clearly better.
        """
        q_terms = set(tokenize(query))
        identifiers = {t for t in q_terms if any(ch.isdigit() for ch in t)}
        out = []
        for i, text in enumerate(texts):
            t_terms = set(tokenize(text))
            coverage = len(q_terms & t_terms) / max(1, len(q_terms))
            exact = len(identifiers & t_terms) / max(1, len(identifiers))
            table_bonus = 0.1 if re.search(r"^\|", text, re.MULTILINE) else 0.0
            prior = self.rank_weight * (1 - i / max(1, len(texts)))
            out.append(coverage + 0.5 * exact + table_bonus + prior)
        return np.array(out, dtype=np.float32)


def get_reranker() -> Any:
    """Return the cross-encoder if it is downloaded, otherwise the fallback."""
    try:
        return CrossEncoderReranker()
    except (FileNotFoundError, ImportError):
        return LexicalReranker()


def rerank(query: str, hits: list[SearchHit], reranker: Any, top_n: int = 5) -> list[SearchHit]:
    """Reorder hits by reranker score and keep the best ``top_n``.

    Args:
        query: The question.
        hits: Candidates from the first retrieval step.
        reranker: Object with ``scores(query, texts)``.
        top_n: Number of hits to keep.

    Returns:
        The reranked hits with new ranks.
    """
    if not hits:
        return []
    scores = reranker.scores(query, [h.chunk.text for h in hits])
    order = np.argsort(-scores, kind="stable")[:top_n]
    return [
        SearchHit(hits[i].chunk, float(scores[i]), rank, "reranked")
        for rank, i in enumerate(order, start=1)
    ]
