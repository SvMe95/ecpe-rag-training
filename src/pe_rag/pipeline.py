"""Assemble the full RAG pipeline from a configuration.

Two named configurations are compared in walkthrough W4: ``NAIVE`` (naive
parser, 800-character chunks without overlap, dense retrieval only, no filters)
and ``IMPROVED`` (the result of walkthrough W3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from pe_rag.chunking import Chunk, chunk_documents
from pe_rag.embeddings import get_embedder
from pe_rag.generation import Answer, generate_answer
from pe_rag.ingestion import Document, load_documents
from pe_rag.llm import LLMClient
from pe_rag.reranking import get_reranker, rerank
from pe_rag.retrieval import BM25Index, HybridRetriever, infer_filters, limit_per_document
from pe_rag.vectorstore import SearchHit, VectorStore


@dataclass(frozen=True)
class PipelineConfig:
    """Every design choice of the pipeline in one place."""

    name: str = "custom"
    parser: str = "table_aware"  # "naive" or "table_aware"
    chunking: str = "structure"  # "fixed", "recursive" or "structure"
    chunk_size: int = 800
    overlap: int = 100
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
        llm: LLMClient | None = None,
        extra_documents: Sequence[Document] = (),
    ) -> None:
        """Parse, chunk, embed and index the corpus according to ``config``.

        Args:
            config: The design choices.
            llm: LLM client for answers; created from the settings if omitted.
            extra_documents: Documents of your own, indexed together with the corpus
                (see ``Document.from_file``).
        """
        self.config = config
        self.llm = llm or LLMClient()
        self.documents: list[Document] = [
            *load_documents(parser=config.parser),
            *extra_documents,
        ]
        self.chunks: list[Chunk] = chunk_documents(
            self.documents,
            config.chunking,
            config.chunk_size,
            config.overlap,
            config.context_headers,
        )
        self.embedder = get_embedder()
        self.store = VectorStore(self.embedder)
        self.store.add(self.chunks)
        self.bm25 = BM25Index(self.chunks)
        self.hybrid = HybridRetriever(self.store, self.bm25, config.candidates)
        self.reranker = get_reranker() if config.rerank else None

    def retrieve(
        self, question: str, k: int = 5, filters: dict[str, Any] | None = None
    ) -> list[SearchHit]:
        """Return the ``k`` best chunks for a question.

        Args:
            question: The user question.
            k: Number of chunks to return.
            filters: Metadata filters; inferred from the question if omitted and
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
            hits = self.store.search(question, n, filters)
        elif self.config.retrieval == "bm25":
            hits = self.bm25.search(question, n, filters)
        else:
            hits = self.hybrid.search(question, n, filters)
        if self.reranker is not None:
            hits = rerank(question, hits, self.reranker, top_n=len(hits))
        if self.config.max_per_doc is not None:
            hits = limit_per_document(hits, self.config.max_per_doc)
        return [replace(hit, rank=rank) for rank, hit in enumerate(hits[:k], start=1)]

    def answer(self, question: str, k: int = 5) -> Answer:
        """Retrieve context and generate a grounded answer with citations."""
        return generate_answer(question, self.retrieve(question, k), self.llm)
