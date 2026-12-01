"""Combine FAISS and BM25 rankings with Reciprocal Rank Fusion."""

import re
from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25L

from backend.config import (
    RETRIEVAL_CANDIDATES,
    RETRIEVAL_MIN_SIMILARITY,
    RETRIEVAL_TOP_K,
    RRF_RANK_CONSTANT,
)
from backend.rag.hybrid_search import fuse_rankings
from backend.rag.vector_store import build_vector_store


@dataclass(frozen=True)
class HybridIndex:
    """Keep both indexes and their shared chunks together for an upload."""

    vector_store: FAISS
    chunks: list[Document]
    bm25: BM25L | None


def tokenize(text: str) -> list[str]:
    """Tokenize case-insensitively while retaining words and numeric identifiers."""
    return re.findall(r"[^\W_]+", text.casefold())


def build_hybrid_index(chunks: list[Document], embeddings: Embeddings) -> HybridIndex:
    """Index the same chunks for vector and keyword search using shared IDs."""
    indexed_chunks = [
        chunk if chunk.id else chunk.model_copy(update={"id": str(position)})
        for position, chunk in enumerate(chunks)
    ]
    tokenized = [tokenize(chunk.page_content) for chunk in indexed_chunks]
    bm25 = BM25L(tokenized) if any(tokenized) else None
    return HybridIndex(build_vector_store(indexed_chunks, embeddings), indexed_chunks, bm25)


def retrieve_chunks(
    vector_store: FAISS,
    question: str,
    top_k: int = RETRIEVAL_TOP_K,
    min_similarity: float | None = RETRIEVAL_MIN_SIMILARITY,
) -> list[tuple[Document, float]]:
    """Return up to top_k chunks and filter by cosine similarity if configured."""
    matches = vector_store.similarity_search_with_score(question, k=top_k)
    # For unit vectors, squared L2 distance equals 2 - 2 * cosine similarity.
    scored = [
        (document, max(-1.0, min(1.0, 1.0 - float(distance) / 2.0)))
        for document, distance in matches
    ]
    return [
        (document, similarity)
        for document, similarity in scored
        if min_similarity is None or similarity >= min_similarity
    ]


def retrieve_hybrid_chunks(
    index: HybridIndex,
    question: str,
    top_k: int = RETRIEVAL_TOP_K,
    candidate_count: int = RETRIEVAL_CANDIDATES,
    rank_constant: int = RRF_RANK_CONSTANT,
    min_similarity: float | None = RETRIEVAL_MIN_SIMILARITY,
) -> list[tuple[Document, float]]:
    """Return the highest fused ranks and their RRF scores."""
    depth = max(top_k, candidate_count)
    dense = [
        document
        for document, _ in retrieve_chunks(index.vector_store, question, depth, min_similarity)
    ]
    lexical = []
    query_tokens = list(dict.fromkeys(tokenize(question)))
    if index.bm25 is not None and query_tokens:
        scores = index.bm25.get_scores(query_tokens)
        ranked = sorted(
            (position for position, score in enumerate(scores) if score > 0),
            key=lambda position: -scores[position],
        )
        lexical = [index.chunks[position] for position in ranked[:depth]]

    return fuse_rankings(dense, lexical, top_k, rank_constant)
