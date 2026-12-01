"""Public document and chunk response types."""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel


class DocumentDetails(BaseModel):
    document_id: UUID
    filename: str
    size_bytes: int
    created_at: datetime
    chunk_count: int
    fallback_used: bool
    indexing_latency_ms: float


class Chunk(BaseModel):
    chunk_id: str
    text: str
    page_number: int | None
    end_page: int | None
    metadata: dict[str, Any]


class HeadingDetails(BaseModel):
    text: str
    page: int | None
    level: int
    number: str | None
    kind: str


class RemovedLineDetails(BaseModel):
    kind: str
    text: str
    page: int | None


class ChunkDetails(BaseModel):
    document: DocumentDetails
    chunk_size: int
    chunk_overlap: int
    average_chunk_length: float
    headings: list[HeadingDetails]
    hierarchy: list[list[str]]
    removed_lines: list[RemovedLineDetails]
    chunks: list[Chunk]
