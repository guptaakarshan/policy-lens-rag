"""FastAPI entry point for Policy RAG."""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from openai import APITimeoutError, AuthenticationError, OpenAIError, RateLimitError

from backend.api import chat, documents, search
from backend.config import CORS_ORIGINS
from backend.services.chat_service import ChatService
from backend.services.document_service import (
    DocumentNotFound, DocumentService, InvalidDocument, UnsupportedDocument, UploadTooLarge,
)


def document_error(request: Request, exc: Exception) -> JSONResponse:
    if isinstance(exc, DocumentNotFound):
        return JSONResponse({"detail": "Document not found."}, status_code=404)
    if isinstance(exc, UnsupportedDocument):
        return JSONResponse({"detail": str(exc)}, status_code=415)
    if isinstance(exc, UploadTooLarge):
        return JSONResponse({"detail": str(exc)}, status_code=413)
    return JSONResponse({"detail": str(exc)}, status_code=422)


def openai_error(request: Request, exc: OpenAIError) -> JSONResponse:
    if isinstance(exc, APITimeoutError):
        return JSONResponse({"detail": "OpenAI request timed out."}, status_code=504)
    if isinstance(exc, RateLimitError):
        return JSONResponse({"detail": "OpenAI rate limit reached. Try again later."}, status_code=429)
    if isinstance(exc, AuthenticationError):
        return JSONResponse({"detail": "OpenAI credentials are invalid."}, status_code=503)
    return JSONResponse({"detail": "OpenAI request failed. Check backend configuration and try again."}, status_code=502)


def create_app() -> FastAPI:
    app = FastAPI(title="Policy RAG API")
    app.state.documents = DocumentService()
    app.state.chat = ChatService(app.state.documents)
    app.add_middleware(
        CORSMiddleware, allow_origins=list(CORS_ORIGINS),
        allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"],
    )
    app.add_exception_handler(DocumentNotFound, document_error)
    app.add_exception_handler(InvalidDocument, document_error)
    app.add_exception_handler(OpenAIError, openai_error)
    for module in (documents, chat, search):
        app.include_router(module.router, prefix="/api")

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/api/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
