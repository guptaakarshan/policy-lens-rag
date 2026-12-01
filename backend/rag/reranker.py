"""Rerank fused policy chunks with a local Sentence Transformers cross-encoder."""

from _thread import LockType
from dataclasses import dataclass
from functools import cache
from math import isfinite
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING

from langchain_core.documents import Document

from backend.config import (
    RERANKER_BATCH_SIZE,
    RERANKER_MAX_LENGTH,
    RERANKER_MODEL,
    RERANKING_ENABLED,
    RETRIEVAL_TOP_K,
)

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


@dataclass(frozen=True)
class RankedChunk:
    """Keep the original chunk and both ranking scores for diagnostics."""

    document: Document
    rrf_score: float
    rrf_rank: int
    cross_encoder_score: float | None


@dataclass(frozen=True)
class RerankingResult:
    """Final candidate order and the subset passed to the answer model."""

    candidates: list[RankedChunk]
    limit: int
    latency_ms: float = 0.0
    status: str = "disabled"

    @property
    def selected(self) -> list[RankedChunk]:
        """Return the chunks selected for answer generation."""
        return self.candidates[:self.limit]


_model_load_lock = Lock()


def load_cross_encoder(model_name: str) -> tuple["CrossEncoder | None", LockType, str | None]:
    """Return the process-wide encoder and its prediction lock."""
    with _model_load_lock:
        return _cached_cross_encoder(model_name)


@cache
def _cached_cross_encoder(model_name: str) -> tuple["CrossEncoder | None", LockType, str | None]:
    """Cache the CPU model or its initialization failure per process."""
    lock = Lock()
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(model_name, device="cpu", max_length=RERANKER_MAX_LENGTH), lock, None
    except Exception as exc:
        return None, lock, type(exc).__name__


def rerank_chunks(
    question: str,
    candidates: list[tuple[Document, float]],
    *,
    enabled: bool = RERANKING_ENABLED,
    limit: int = RETRIEVAL_TOP_K,
) -> RerankingResult:
    """Score all pairs at once and preserve RRF order if scoring fails."""
    ranked = [
        RankedChunk(document, score, rank, None)
        for rank, (document, score) in enumerate(candidates, 1)
    ]
    if not ranked:
        return RerankingResult(ranked, limit, status="no candidates")
    if not enabled:
        return RerankingResult(ranked, limit)

    start = perf_counter()
    try:
        model, lock, error = load_cross_encoder(RERANKER_MODEL)
        if model is None:
            status = f"RRF fallback: model initialization failed ({error})"
        else:
            pairs = [(question, row.document.page_content) for row in ranked]
            # The tokenizer truncates the pair at the configured model length.
            with lock:
                scores = [float(score) for score in model.predict(
                    pairs, batch_size=RERANKER_BATCH_SIZE, show_progress_bar=False,
                )]
            if len(scores) != len(ranked) or not all(isfinite(score) for score in scores):
                raise ValueError("Invalid cross-encoder scores")
            ranked = [
                RankedChunk(row.document, row.rrf_score, row.rrf_rank, score)
                for row, score in sorted(zip(ranked, scores), key=lambda pair: -pair[1])
            ]
            status = "reranked"
    except Exception as exc:
        status = f"RRF fallback: scoring failed ({type(exc).__name__})"
    return RerankingResult(ranked, limit, (perf_counter() - start) * 1000, status)

