"""Prepare and manage isolated indexes for the lifetime of the server."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from threading import Lock
from time import perf_counter
from uuid import UUID, uuid4

from langchain_core.documents import Document

from backend.config import MAX_UPLOAD_BYTES
from backend.rag.chunking import ChunkingResult, ChunkingSettings
from backend.rag.rag_chain import DocumentPreparationError, index_document
from backend.rag.retriever import HybridIndex
from backend.schemas.document import Chunk, ChunkDetails, DocumentDetails, HeadingDetails, RemovedLineDetails


class DocumentNotFound(Exception):
    """The requested document is absent from this server's registry."""


class InvalidDocument(ValueError):
    """The upload could not be processed as a policy document."""


class UnsupportedDocument(InvalidDocument):
    """The uploaded file type is unsupported."""


class UploadTooLarge(InvalidDocument):
    """The uploaded file exceeded the size limit."""


@dataclass(frozen=True)
class PreparedDocument:
    details: DocumentDetails
    index: HybridIndex
    chunking: ChunkingResult


def chunk_response(chunk: Document, document_id: UUID) -> Chunk:
    return Chunk(
        chunk_id=chunk.metadata["chunk_id"],
        text=chunk.page_content,
        page_number=chunk.metadata.get("page_number"),
        end_page=chunk.metadata.get("end_page"),
        metadata={**chunk.metadata, "document_id": str(document_id)},
    )


class DocumentService:
    def __init__(self) -> None:
        self._documents: dict[UUID, PreparedDocument] = {}
        self._lock = Lock()
        self.settings = ChunkingSettings()

    def upload(self, filename: str, content: bytes) -> DocumentDetails:
        start = perf_counter()
        filename = PureWindowsPath(filename).name
        suffix = Path(filename).suffix.lower()
        if suffix not in {".pdf", ".txt"}:
            raise UnsupportedDocument("Upload a PDF or UTF-8 text file.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise UploadTooLarge(f"Maximum upload size is {MAX_UPLOAD_BYTES} bytes.")
        if not content.strip():
            raise InvalidDocument("The uploaded file is empty.")
        if suffix == ".pdf" and b"%PDF-" not in content[:1024]:
            raise InvalidDocument("Upload a valid PDF.")
        if suffix == ".txt" and (b"\0" in content or content.startswith(b"%PDF-")):
            raise InvalidDocument("Upload a UTF-8 text file.")

        try:
            index, chunking = index_document(filename, content, self.settings)
        except DocumentPreparationError as exc:
            raise InvalidDocument(str(exc)) from exc

        details = DocumentDetails(
            document_id=uuid4(),
            filename=filename,
            size_bytes=len(content),
            created_at=datetime.now(timezone.utc),
            chunk_count=len(chunking.chunks),
            fallback_used=chunking.fallback_used,
            indexing_latency_ms=(perf_counter() - start) * 1000,
        )
        with self._lock:
            self._documents[details.document_id] = PreparedDocument(details, index, chunking)
        return details

    def list(self) -> list[DocumentDetails]:
        with self._lock:
            return [document.details for document in self._documents.values()]

    def get(self, document_id: UUID) -> PreparedDocument:
        with self._lock:
            document = self._documents.get(document_id)
        if document is None:
            raise DocumentNotFound
        return document

    def delete(self, document_id: UUID) -> None:
        with self._lock:
            document = self._documents.pop(document_id, None)
        if document is None:
            raise DocumentNotFound

    def chunks(self, document_id: UUID) -> ChunkDetails:
        document = self.get(document_id)
        result = document.chunking
        return ChunkDetails(
            document=document.details,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            average_chunk_length=sum(len(chunk.page_content) for chunk in result.chunks) / len(result.chunks),
            headings=[
                HeadingDetails(
                    text=heading.line.text, page=heading.line.page, level=heading.level,
                    number=heading.number, kind=heading.kind,
                )
                for heading in result.headings
            ],
            hierarchy=result.hierarchy,
            removed_lines=[
                RemovedLineDetails(kind=line.kind, text=line.text, page=line.page)
                for line in result.removed
            ],
            chunks=[chunk_response(chunk, document_id) for chunk in result.chunks],
        )
