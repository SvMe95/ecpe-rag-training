"""Reranking: score the top candidates of the first retrieval step again.

A reranker reads the question and each candidate together and orders the candidates anew.
It is slower than the first retrieval step, so it only sees the top 20 or so candidates.
In LangChain a reranker is a document compressor: ``compress_documents(docs, query)``
returns the documents in their new order.

``LexicalReranker`` compares the words and identifiers of question and chunk and needs no
model. ``llm_reranker`` returns LangChain's ``LLMListwiseRerank``: the language model of
the course reads all candidates in one request and returns their numbers sorted by
relevance, at the price of one request per question.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.language_models import BaseChatModel

from pe_rag.llm import get_chat_model
from pe_rag.retrieval import tokenize


class LexicalReranker(BaseDocumentCompressor):
    """Word comparison: exact identifiers and term coverage, no model needed.

    It rewards chunks that contain the product codes, revision letters and numbers of the
    question, and the share of question terms they cover. It reads words only, so it does
    not replace a model that understands the passage.
    """

    name: str = "lexical reranker (word comparison, no model)"
    rank_weight: float = 1.0

    def scores(self, query: str, texts: list[str]) -> list[float]:
        """Score each text by term coverage and exact identifier matches.

        The texts arrive in first-stage order. Word counts alone are a weak signal, so a
        small prior (``rank_weight``) keeps that order unless the lexical evidence is
        clearly better.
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
        return out

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        """Return the documents sorted by their scores, best first."""
        scores = self.scores(query, [doc.page_content for doc in documents])
        order = sorted(range(len(documents)), key=lambda i: -scores[i])
        return [documents[i] for i in order]


def llm_reranker(model: BaseChatModel | None = None, top_n: int = 20) -> BaseDocumentCompressor:
    """Return LangChain's ``LLMListwiseRerank`` with the model of the course.

    The model receives the question and the numbered candidates in one request and returns
    the numbers sorted from most to least relevant, as a JSON list. A candidate whose number
    the model leaves out drops out of the ranking.

    Args:
        model: The chat model. ``get_chat_model()`` if omitted.
        top_n: How many of the sorted candidates to keep.

    Returns:
        The reranker.
    """
    from langchain_classic.retrievers.document_compressors import LLMListwiseRerank

    return LLMListwiseRerank.from_llm(model or get_chat_model(), top_n=top_n)


def reranker_name(reranker: Any) -> str:
    """Name a reranker in one line, for tables and charts."""
    if reranker is None:
        return "none"
    if isinstance(reranker, LexicalReranker):
        return reranker.name
    return f"{type(reranker).__name__} (language model, one request per question)"


def get_reranker() -> BaseDocumentCompressor:
    """Return the reranker of the improved pipeline: the word comparison, no request needed."""
    return LexicalReranker()


def rerank(query: str, docs: list[Document], reranker: BaseDocumentCompressor) -> list[Document]:
    """Order the candidates with a reranker. Best first.

    A language model can name a candidate twice or name a number that no candidate has.
    The first mention counts, and an unknown number keeps the order of the first stage.
    """
    try:
        ordered = list(reranker.compress_documents(docs, query))
    except IndexError:  # LLMListwiseRerank looks up each number the model returned
        return list(docs)
    seen: set[str | None] = set()
    unique = []
    for doc in ordered:
        if doc.id not in seen:
            seen.add(doc.id)
            unique.append(doc)
    return unique
