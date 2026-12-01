"""Stateless retrieval and question answering contracts."""

from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, StringConstraints

from backend.config import MAX_QUESTION_LENGTH
from backend.schemas.document import Chunk


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_LENGTH)
    ]


class RankedChunk(Chunk):
    rank: int
    rrf_rank: int
    rrf_score: float
    cross_encoder_score: float | None


class RetrievalDiagnostics(BaseModel):
    candidate_count: int
    selected_count: int
    reranking_status: str
    reranking_latency_ms: float
    retrieval_latency_ms: float


class SearchResponse(BaseModel):
    document_id: UUID
    chunks: list[RankedChunk]
    diagnostics: RetrievalDiagnostics


class Citation(BaseModel):
    number: int
    filename: str
    page_number: int | None
    end_page: int | None
    text: str
    chunk_id: str
    rrf_score: float


class ChatResponse(BaseModel):
    document_id: UUID
    answer: str
    citations: list[Citation]
    diagnostics: RetrievalDiagnostics
    generation_latency_ms: float
    total_latency_ms: float
