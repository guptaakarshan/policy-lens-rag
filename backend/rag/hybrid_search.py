"""Fuse dense and lexical chunk rankings with Reciprocal Rank Fusion."""

from langchain_core.documents import Document

from backend.config import RRF_RANK_CONSTANT


def fuse_rankings(
    dense: list[Document], lexical: list[Document], top_k: int,
    rank_constant: int = RRF_RANK_CONSTANT,
) -> list[tuple[Document, float]]:
    fused: dict[str | None, tuple[Document, float]] = {}
    for ranking in (dense, lexical):
        for rank, document in enumerate(ranking, 1):
            _, score = fused.get(document.id, (document, 0.0))
            fused[document.id] = (document, score + 1.0 / (rank_constant + rank))
    # Stable sorting prefers the vector ranking when fused scores tie.
    return sorted(fused.values(), key=lambda result: -result[1])[:top_k]
