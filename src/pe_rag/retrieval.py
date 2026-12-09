"""Search the chunks: semantic search, BM25, hybrid search and query rewriting.

Dense retrieval (semantic search) finds paraphrases but can miss exact identifiers such
as "SH1200" or "Rev B". BM25 matches exact terms but misses synonyms. Hybrid search runs
both and fuses the two ranked lists with LangChain's ``EnsembleRetriever``.

Every search is a LangChain retriever: ``invoke(question)`` returns the chunks, best first.
BM25 is written out in this module, so that every step of its score is visible, and
wrapped as a retriever like the others.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore, VectorStoreRetriever

from pe_rag.vectorstore import matches_filters, metadata_filter

# Document IDs such as DS-002-B or 8D-302-A: number of the document family, then revision letter.
# The prefixes are the document types of the corpus, so lot IDs such as L2604-022 do not match.
DOC_NUMBER = re.compile(r"\b((?:8D|AN|DS|FA|FM|ML|PS|QR|SQ|WI)-\d{3})(?:-([A-Z]))?\b")

_STOPWORD_TEXT = (
    "a an the of for to in on at by and or is are was were be what which who how does "
    "do with from this that it its as than can should"
)
STOPWORDS = set(_STOPWORD_TEXT.split())


def tokenize(text: str) -> list[str]:
    """Split text into lower-case search terms.

    Product codes such as ``SH1200`` also yield their number (``1200``), so a
    query for "1200 V" finds the SH1200 documents.
    """
    tokens = []
    for word in re.findall(r"[a-z0-9]+(?:[.,][0-9]+)?", text.lower()):
        if word in STOPWORDS:
            continue
        tokens.append(word)
        digits = re.sub(r"^[a-z]+", "", word)
        if digits and digits != word and digits[0].isdigit():
            tokens.append(digits)
    return tokens


class BM25Index:
    """Okapi BM25 over chunk texts, written out so every step is visible."""

    def __init__(self, chunks: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        """Build the index.

        Args:
            chunks: The chunks to index.
            k1: Term-frequency saturation (higher: repeated terms count more).
            b: Length normalisation (0: none, 1: full).
        """
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.term_counts = [Counter(tokenize(c.page_content)) for c in chunks]
        self.lengths = [sum(tc.values()) for tc in self.term_counts]
        self.avg_length = sum(self.lengths) / max(1, len(self.lengths))
        document_frequency: Counter[str] = Counter()
        for tc in self.term_counts:
            document_frequency.update(tc.keys())
        n = len(chunks)
        # Rare terms (low document frequency) get a high weight.
        self.idf = {
            term: math.log((n - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in document_frequency.items()
        }

    def score(self, query: str, index: int) -> float:
        """BM25 score of one chunk for a query."""
        tc, length = self.term_counts[index], self.lengths[index]
        total = 0.0
        for term in tokenize(query):
            if term not in tc:
                continue
            tf = tc[term]
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
            total += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / (tf + norm)
        return total

    def search(
        self, query: str, k: int = 5, filters: dict[str, Any] | None = None
    ) -> list[tuple[Document, float]]:
        """Return the ``k`` best chunks with their BM25 scores. Chunks scoring 0 are left out."""
        scored = [
            (self.score(query, i), i)
            for i, c in enumerate(self.chunks)
            if matches_filters(c.metadata, filters)
        ]
        scored = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])[:k]
        return [(self.chunks[i], score) for score, i in scored]


class BM25Retriever(BaseRetriever):
    """Keyword search with BM25 as a LangChain retriever."""

    index: BM25Index
    k: int = 5
    filters: dict[str, Any] | None = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [doc for doc, _ in self.index.search(query, self.k, self.filters)]


def dense_retriever(
    store: InMemoryVectorStore, k: int = 5, filters: dict[str, Any] | None = None
) -> VectorStoreRetriever:
    """Semantic search in the vector store as a retriever, with optional metadata filters."""
    search_kwargs: dict[str, Any] = {"k": k}
    if filters:
        search_kwargs["filter"] = metadata_filter(filters)
    return store.as_retriever(search_kwargs=search_kwargs)


def hybrid_retriever(
    store: InMemoryVectorStore,
    index: BM25Index,
    k: int = 20,
    filters: dict[str, Any] | None = None,
) -> BaseRetriever:
    """Semantic search and BM25 together, fused with Reciprocal Rank Fusion.

    Each of the two retrievers contributes its ``k`` best chunks. ``EnsembleRetriever``
    gives every chunk the sum of ``weight / (60 + rank)`` over both lists and sorts by it.
    A chunk that both lists rank high comes first, and the scores of the two methods never
    have to be compared. The filters are set on both retrievers, because the
    ``EnsembleRetriever`` passes only the question on.

    Args:
        store: The vector store of the chunks.
        index: The BM25 index of the same chunks.
        k: Chunks per method. The fused list holds up to twice as many.
        filters: Metadata filters for both methods.

    Returns:
        The retriever.
    """
    from langchain_classic.retrievers import EnsembleRetriever

    return EnsembleRetriever(
        retrievers=[
            dense_retriever(store, k, filters),
            BM25Retriever(index=index, k=k, filters=filters),
        ],
        weights=[0.5, 0.5],
        c=60,
        id_key="chunk_id",  # the same chunk from both lists counts once
    )


def rewriting_retriever(retriever: BaseRetriever, model: BaseChatModel) -> BaseRetriever:
    """Let the model rewrite the question into three search queries (step W3.8).

    LangChain's ``MultiQueryRetriever`` asks the model for three versions of the question,
    searches with each of them and with the question itself, and returns every chunk it
    found once. The union is no ranking: a reranker orders it afterwards.

    Args:
        retriever: The search to run for each query.
        model: The chat model that writes the queries.

    Returns:
        The retriever.
    """
    from langchain_classic.retrievers import MultiQueryRetriever

    return MultiQueryRetriever.from_llm(retriever=retriever, llm=model, include_original=True)


def limit_per_document(docs: list[Document], max_per_doc: int) -> list[Document]:
    """Keep at most ``max_per_doc`` chunks per document, in rank order.

    Several chunks of one document can fill the whole context. Limiting them
    leaves room for the second document of a multi-document answer.
    """
    counts: Counter[str] = Counter()
    kept = []
    for doc in docs:
        doc_id = doc.metadata["doc_id"]
        if counts[doc_id] < max_per_doc:
            counts[doc_id] += 1
            kept.append(doc)
    return kept


def infer_filters(question: str, products: tuple[str, ...] = ("SH750", "SH1200", "IH1200")) -> dict:
    """Derive metadata filters from the wording of a question.

    A single named product restricts the search to that product. A single named
    document ID ("8D-302-A") restricts it to that document and, through its
    letter, to that revision. A named revision ("Rev A") selects that revision,
    otherwise only current revisions are searched, because superseded documents
    must not answer current questions.

    Args:
        question: The user question.
        products: Product codes to look for.

    Returns:
        A filter dictionary for ``matches_filters``.
    """
    filters: dict[str, Any] = {}
    named = [p for p in products if re.search(rf"\b{p}\b", question, re.IGNORECASE)]
    if len(named) == 1:
        filters["product"] = named[0]
    documents = {m.group(1): m.group(2) for m in DOC_NUMBER.finditer(question)}
    if len(documents) == 1:
        number, letter = next(iter(documents.items()))
        filters["doc_number"] = number
        if letter:
            filters["revision"] = letter
    revision = re.search(r"\bRev(?:ision)?\.?\s+([A-Z])\b", question)
    if revision:
        filters["revision"] = revision.group(1)
    if "revision" not in filters:
        filters["current_only"] = True
    return filters
