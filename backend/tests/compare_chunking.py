"""Small offline comparison of evidence retrieval across chunking strategies."""

from hashlib import sha256
from pathlib import Path
from unittest import TestCase

from langchain_core.embeddings import Embeddings

from backend.rag.chunking import ChunkingSettings, chunk_documents
from backend.rag.document_loader import load_documents
from backend.rag.retriever import build_hybrid_index, retrieve_hybrid_chunks, tokenize
from test_section_chunking import make_layout_pdf


class TokenEmbeddings(Embeddings):
    """Deterministic token vectors for an offline FAISS and BM25 comparison."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 512
        for token in tokenize(text):
            bucket = int.from_bytes(sha256(token.encode()).digest()[:2], "big") % len(vector)
            vector[bucket] += 1
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class StrategyComparison(TestCase):
    def test_compare_sample_policies(self) -> None:
        sample = Path(__file__).resolve().parents[2] / "sample_policy.txt"
        cases = [
            (sample.name, sample.read_bytes(), [
                ("Who approves international travel?", ("department head",)),
                ("When must I submit travel expense claims?", ("30 calendar days",)),
            ]),
            ("sample_eligibility.pdf", make_layout_pdf(), [
                ("Who qualifies, and what exception applies to emergency leave?",
                 ("probationary period", "exception applies to emergency leave")),
            ]),
        ]
        for name, content, questions in cases:
            documents = load_documents(name, content)
            for section_aware in (False, True):
                result = chunk_documents(documents, ChunkingSettings(section_aware=section_aware))
                index = build_hybrid_index(result.chunks, TokenEmbeddings())
                label = "section-aware" if section_aware else "normal"
                average = sum(len(chunk.page_content) for chunk in result.chunks) / len(result.chunks)
                print(f"\n{name} | {label} | chunks={len(result.chunks)} | mean_chars={average:.1f}")
                for question, evidence in questions:
                    hits = retrieve_hybrid_chunks(index, question)
                    first = next((rank for rank, (doc, _) in enumerate(hits, 1)
                                  if all(text in doc.page_content for text in evidence)), None)
                    joined = "\n".join(doc.page_content for doc, _ in hits)
                    combined = all(text in joined for text in evidence)
                    self.assertTrue(combined, question)
                    print(f"  {question} | complete evidence in one chunk: {first or 'none'} | across top four: {combined}")

