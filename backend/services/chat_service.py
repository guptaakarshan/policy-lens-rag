"""Retrieve and answer each question independently."""

from time import perf_counter

from backend.rag.rag_chain import answer_question, citation_numbers, retrieve_for_answer
from backend.rag.reranker import RerankingResult
from backend.schemas.chat import (
    ChatResponse, Citation, QuestionRequest, RankedChunk, RetrievalDiagnostics, SearchResponse,
)
from backend.services.document_service import DocumentService, PreparedDocument, chunk_response


def retrieve(
    request: QuestionRequest, document: PreparedDocument,
) -> tuple[RerankingResult, RetrievalDiagnostics]:
    start = perf_counter()
    result = retrieve_for_answer(request.question, document.index)
    return result, RetrievalDiagnostics(
        candidate_count=len(result.candidates),
        selected_count=len(result.selected),
        reranking_status=result.status,
        reranking_latency_ms=result.latency_ms,
        retrieval_latency_ms=(perf_counter() - start) * 1000,
    )


class ChatService:
    def __init__(self, documents: DocumentService) -> None:
        self.documents = documents

    def search(self, request: QuestionRequest) -> SearchResponse:
        document = self.documents.get(request.document_id)
        retrieval, diagnostics = retrieve(request, document)
        return SearchResponse(
            document_id=request.document_id,
            chunks=[
                RankedChunk(
                    **chunk_response(row.document, request.document_id).model_dump(),
                    rank=rank,
                    rrf_rank=row.rrf_rank,
                    rrf_score=row.rrf_score,
                    cross_encoder_score=row.cross_encoder_score,
                )
                for rank, row in enumerate(retrieval.candidates, 1)
            ],
            diagnostics=diagnostics,
        )

    def chat(self, request: QuestionRequest) -> ChatResponse:
        start = perf_counter()
        document = self.documents.get(request.document_id)
        retrieval, diagnostics = retrieve(request, document)
        generation_start = perf_counter()
        answer, sources = answer_question(request.question, document.index, retrieval=retrieval)
        generation_latency_ms = (perf_counter() - generation_start) * 1000
        cited_numbers = citation_numbers(answer)
        citations = [
            Citation(
                number=number,
                filename=source.filename,
                page_number=source.page_number,
                end_page=source.end_page,
                text=source.text,
                rrf_score=source.rrf_score,
                chunk_id=retrieval.selected[number - 1].document.metadata["chunk_id"],
            )
            for number, source in enumerate(sources, 1)
            if number in cited_numbers
        ]
        return ChatResponse(
            document_id=request.document_id,
            answer=answer,
            citations=citations,
            diagnostics=diagnostics,
            generation_latency_ms=generation_latency_ms,
            total_latency_ms=(perf_counter() - start) * 1000,
        )
