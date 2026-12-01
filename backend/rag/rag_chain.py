"""Orchestrate document indexing, retrieval and cited answer generation."""

import re
from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser

from backend.config import RETRIEVAL_CANDIDATES
from backend.rag.chunking import ChunkingResult, ChunkingSettings, chunk_documents
from backend.rag.document_loader import load_documents
from backend.rag.embeddings import create_embeddings
from backend.rag.llm import create_llm
from backend.rag.prompts import ANSWER_PROMPT, NO_EVIDENCE
from backend.rag.reranker import RerankingResult, rerank_chunks
from backend.rag.retriever import HybridIndex, build_hybrid_index, retrieve_hybrid_chunks


@dataclass(frozen=True)
class SourceExcerpt:
    """A ranked policy excerpt and its citation details."""

    filename: str
    page_number: int | None
    text: str
    rrf_score: float
    end_page: int | None = None

    @property
    def location(self) -> str:
        """Format the source with its page number when available."""
        if self.page_number is None:
            return self.filename
        if self.end_page is not None and self.end_page != self.page_number:
            return f"{self.filename}, pages {self.page_number}–{self.end_page}"
        return f"{self.filename}, page {self.page_number}"


class DocumentPreparationError(ValueError):
    """The uploaded document could not be extracted or chunked."""


def citation_numbers(answer: str) -> set[int]:
    """Read numbered citation labels from a generated answer."""
    return {int(number) for number in re.findall(r"\[([0-9]+)\]", answer)}


def index_document(
    filename: str, content: bytes, settings: ChunkingSettings = ChunkingSettings(),
) -> tuple[HybridIndex, ChunkingResult]:
    """Return the upload's searchable index and chunking diagnostics."""
    try:
        result = chunk_documents(load_documents(filename, content), settings)
    except ValueError as exc:
        raise DocumentPreparationError(str(exc)) from exc
    if not result.chunks:
        raise DocumentPreparationError("No indexable text found in the uploaded document.")
    return build_hybrid_index(result.chunks, create_embeddings()), result


def retrieve_for_answer(question: str, index: HybridIndex) -> RerankingResult:
    """Fuse both rankings and rerank the candidate pool for answer generation."""
    candidates = retrieve_hybrid_chunks(
        index, question, top_k=RETRIEVAL_CANDIDATES, candidate_count=RETRIEVAL_CANDIDATES,
    )
    return rerank_chunks(question, candidates)


def answer_question(
    question: str, index: HybridIndex, *, retrieval: RerankingResult | None = None,
) -> tuple[str, list[SourceExcerpt]]:
    """Retrieve excerpts, invoke the LCEL chain and validate citation labels."""
    if retrieval is None:
        retrieval = retrieve_for_answer(question, index)
    sources = [
        SourceExcerpt(
            filename=row.document.metadata["filename"],
            page_number=row.document.metadata.get("page_number"),
            text=row.document.page_content,
            rrf_score=row.rrf_score,
            end_page=row.document.metadata.get("end_page"),
        )
        for row in retrieval.selected
    ]
    if not sources:
        return NO_EVIDENCE, sources

    context = "\n\n".join(
        f"[{number}] {source.location}\n{source.text}"
        for number, source in enumerate(sources, 1)
    )
    chain = ANSWER_PROMPT | create_llm() | StrOutputParser()
    answer = chain.invoke({"question": question, "context": context}).strip()
    citations = citation_numbers(answer)
    if not citations or not citations.issubset(range(1, len(sources) + 1)):
        answer = NO_EVIDENCE
    return answer, sources
