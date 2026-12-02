"""Lexical search (BM25), hybrid search, reciprocal rank fusion and query rewriting.

Dense retrieval finds paraphrases but can miss exact identifiers such as
"SH1200" or "Rev B". BM25 matches exact terms but misses synonyms. Hybrid
search runs both and fuses the two ranked lists.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import TYPE_CHECKING, Any

from pe_rag.chunking import Chunk
from pe_rag.vectorstore import SearchHit, VectorStore, matches_filters

if TYPE_CHECKING:
    from pe_rag.llm import LLMClient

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

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        """Build the index.

        Args:
            chunks: The chunks to index.
            k1: Term-frequency saturation (higher: repeated terms count more).
            b: Length normalisation (0: none, 1: full).
        """
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.term_counts = [Counter(tokenize(c.text)) for c in chunks]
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
    ) -> list[SearchHit]:
        """Return the ``k`` best chunks by BM25 score."""
        scored = [
            (self.score(query, i), i)
            for i, c in enumerate(self.chunks)
            if matches_filters(c.metadata, filters)
        ]
        scored = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])[:k]
        return [
            SearchHit(self.chunks[i], score, rank, "bm25")
            for rank, (score, i) in enumerate(scored, start=1)
        ]


def reciprocal_rank_fusion(
    result_lists: list[list[SearchHit]], k: int = 60, top_n: int = 10
) -> list[SearchHit]:
    """Fuse ranked lists: each chunk scores the sum of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for hits in result_lists:
        for hit in hits:
            cid = hit.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + hit.rank)
            chunks[cid] = hit.chunk
    ranked = sorted(scores, key=lambda cid: -scores[cid])[:top_n]
    return [SearchHit(chunks[c], scores[c], rank, "hybrid") for rank, c in enumerate(ranked, 1)]


class HybridRetriever:
    """Dense plus BM25 retrieval, fused with reciprocal rank fusion."""

    def __init__(self, store: VectorStore, bm25: BM25Index, candidates: int = 20) -> None:
        """Combine a vector store and a BM25 index.

        Args:
            store: Dense index.
            bm25: Lexical index over the same chunks.
            candidates: How many results each method contributes to the fusion.
        """
        self.store, self.bm25, self.candidates = store, bm25, candidates

    def search(
        self, query: str, k: int = 5, filters: dict[str, Any] | None = None
    ) -> list[SearchHit]:
        """Run both searches and fuse their rankings."""
        dense = self.store.search(query, self.candidates, filters)
        lexical = self.bm25.search(query, self.candidates, filters)
        return reciprocal_rank_fusion([dense, lexical], top_n=max(k, self.candidates))[:k]


# Query rewriting (step W3.7): the instruction to the model and the format of its answer.
# The JSON schema makes the model return a list of strings that the code can read safely.
REWRITE_INSTRUCTION = (
    "Rewrite the question into three short search queries for a document search. "
    "Expand abbreviations such as EOL and use the terms of the documents. "
    "Return them as variants."
)
VARIANTS_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "query_variants",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"variants": {"type": "array", "items": {"type": "string"}}},
            "required": ["variants"],
            "additionalProperties": False,
        },
    },
}


def rewrite_query(llm: LLMClient, question: str) -> tuple[list[str], str]:
    """Let the model rewrite a vague question into three search queries.

    Args:
        llm: The client of the course model.
        question: The question as it was asked.

    Returns:
        The search queries, and where the answer came from: "live", "cache" or "stub".
    """
    reply = llm.chat(
        [
            {"role": "system", "content": REWRITE_INSTRUCTION},
            {"role": "user", "content": question},
        ],
        response_format=VARIANTS_FORMAT,
    )
    return json.loads(reply.text)["variants"], reply.source


def limit_per_document(hits: list[SearchHit], max_per_doc: int) -> list[SearchHit]:
    """Keep at most ``max_per_doc`` chunks per document, in rank order.

    Several chunks of one document can fill the whole context. Limiting them
    leaves room for the second document of a multi-document answer.
    """
    counts: Counter[str] = Counter()
    kept = []
    for hit in hits:
        if counts[hit.doc_id] < max_per_doc:
            counts[hit.doc_id] += 1
            kept.append(hit)
    return kept


def infer_filters(question: str, products: tuple[str, ...] = ("SH750", "SH1200", "IH1200")) -> dict:
    """Derive metadata filters from the wording of a question.

    A single named product restricts the search to that product. A single named
    document ID ("8D-302-A") restricts it to that document and, through its
    letter, to that revision. A named revision ("Rev A") selects that revision;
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
