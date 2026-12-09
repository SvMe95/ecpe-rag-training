"""Assemble the full RAG pipeline from a configuration.

Two named configurations are compared in walkthrough W4: ``NAIVE`` (naive parser,
800-character chunks without overlap, semantic search only, no filters) and
``IMPROVED`` (the result of walkthrough W3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from pe_rag.chunking import chunk_documents
from pe_rag.generation import ANSWER_PROMPT, Answer, format_context, generate_answer
from pe_rag.ingestion import load_documents
from pe_rag.llm import get_chat_model
from pe_rag.reranking import get_reranker, rerank
from pe_rag.retrieval import (
    BM25Index,
    BM25Retriever,
    dense_retriever,
    hybrid_retriever,
    infer_filters,
    limit_per_document,
)
from pe_rag.vectorstore import build_vector_store


@dataclass(frozen=True)
class PipelineConfig:
    """Every design choice of the pipeline in one place."""

    name: str = "custom"
    parser: str = "table_aware"  # "naive" or "table_aware"
    chunking: str = "structure"  # "fixed", "recursive" or "structure"
    chunk_size: int = 1000
    overlap: int = 0
    context_headers: bool = True
    retrieval: str = "hybrid"  # "dense", "bm25" or "hybrid"
    use_filters: bool = True
    rerank: bool = True
    candidates: int = 20
    max_per_doc: int | None = 2  # None: no limit

    def with_changes(self, **changes: Any) -> PipelineConfig:
        """Return a copy with some settings changed and leave this configuration as it is."""
        return replace(self, **changes)


NAIVE = PipelineConfig(
    name="baseline",
    parser="naive",
    chunking="fixed",
    chunk_size=800,
    overlap=0,
    context_headers=False,
    retrieval="dense",
    use_filters=False,
    rerank=False,
    max_per_doc=None,
)
IMPROVED = PipelineConfig(name="improved")


class RagPipeline:
    """Index the corpus once, then retrieve and answer questions."""

    def __init__(
        self,
        config: PipelineConfig = IMPROVED,
        model: BaseChatModel | None = None,
        reranker: Any = None,
    ) -> None:
        """Parse, chunk, embed and index the corpus according to ``config``.

        Args:
            config: The design choices.
            model: Chat model for answers. ``get_chat_model()`` if omitted.
            reranker: The reranker used when ``config.rerank`` is set, for example
                ``llm_reranker()``. ``get_reranker()`` chooses one if omitted.
        """
        self.config = config
        self.model = model or get_chat_model()
        self.documents: list[Document] = load_documents(parser=config.parser)
        self.chunks: list[Document] = chunk_documents(
            self.documents,
            config.chunking,
            config.chunk_size,
            config.overlap,
            config.context_headers,
        )
        self.store = build_vector_store(self.chunks)
        self.bm25 = BM25Index(self.chunks)
        self.reranker = (reranker or get_reranker()) if config.rerank else None

    def retrieve(
        self, question: str, k: int = 5, filters: dict[str, Any] | None = None
    ) -> list[Document]:
        """Return the ``k`` best chunks for a question.

        Args:
            question: The user question.
            k: Number of chunks to return.
            filters: Metadata filters. Inferred from the question if omitted and
                ``use_filters`` is set.

        Returns:
            The retrieved chunks, best first.
        """
        if filters is None and self.config.use_filters:
            filters = infer_filters(question)
        # Fetch more candidates when a later step reorders or thins them out.
        wide = self.reranker is not None or self.config.max_per_doc is not None
        n = self.config.candidates if wide else k
        if self.config.retrieval == "dense":
            first_stage = dense_retriever(self.store, n, filters)
        elif self.config.retrieval == "bm25":
            first_stage = BM25Retriever(index=self.bm25, k=n, filters=filters)
        else:
            first_stage = hybrid_retriever(self.store, self.bm25, n, filters)
        docs = first_stage.invoke(question)[:n]
        if self.reranker is not None:
            docs = rerank(question, docs, self.reranker)
        if self.config.max_per_doc is not None:
            docs = limit_per_document(docs, self.config.max_per_doc)
        return docs[:k]

    def chain(self, k: int = 5) -> Runnable:
        """Return the whole pipeline as one LangChain chain: question in, answer text out.

        The question goes two ways: to the retrieval, whose chunks become the context
        blocks, and unchanged to the prompt. Prompt, model and parser follow.
        """
        retrieve = RunnableLambda(lambda question: self.retrieve(question, k), name="retrieve")
        context = retrieve | RunnableLambda(format_context, name="format_context")
        inputs = {"context": context, "question": RunnablePassthrough()}
        return inputs | ANSWER_PROMPT | self.model | StrOutputParser()

    def answer(self, question: str, k: int = 5) -> Answer:
        """Retrieve context and generate a grounded answer with citations."""
        return generate_answer(question, self.retrieve(question, k), self.model)

    def answer_all(
        self, questions: Sequence[str], k: int = 5, max_concurrency: int = 8
    ) -> list[Answer]:
        """Answer several questions at the same time with LangChain's ``batch``.

        Args:
            questions: The user questions.
            k: Number of chunks in the context of each answer.
            max_concurrency: How many questions are answered at the same time.

        Returns:
            The answers in the order of the questions.
        """
        answer = RunnableLambda(lambda question: self.answer(question, k), name="answer")
        return answer.batch(list(questions), config={"max_concurrency": max_concurrency})
