"""Routes for document upload, inspection and deletion."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Request, Response, UploadFile

from backend.config import MAX_UPLOAD_BYTES
from backend.schemas.document import ChunkDetails, DocumentDetails
from backend.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["documents"])


def get_documents(request: Request) -> DocumentService:
    return request.app.state.documents


Documents = Annotated[DocumentService, Depends(get_documents)]


@router.post("/upload", status_code=201)
def upload(file: Annotated[UploadFile, File()], documents: Documents) -> DocumentDetails:
    try:
        return documents.upload(file.filename or "", file.file.read(MAX_UPLOAD_BYTES + 1))
    finally:
        file.file.close()


@router.get("")
def list_documents(documents: Documents) -> list[DocumentDetails]:
    return documents.list()


@router.get("/{document_id}")
def get_document(document_id: UUID, documents: Documents) -> DocumentDetails:
    return documents.get(document_id).details


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: UUID, documents: Documents) -> Response:
    documents.delete(document_id)
    return Response(status_code=204)


@router.get("/{document_id}/chunks")
def get_chunks(document_id: UUID, documents: Documents) -> ChunkDetails:
    return documents.chunks(document_id)
