"""Local tests that run without OpenAI credentials or network access."""

from io import BytesIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from backend.rag.chunking import split_documents
from backend.rag import document_loader
from backend.rag.document_loader import load_documents
from backend.rag.prompts import NO_EVIDENCE
from backend.rag.rag_chain import answer_question
from backend.rag.reranker import rerank_chunks
from backend.rag.retriever import build_hybrid_index, retrieve_chunks, retrieve_hybrid_chunks
from backend.rag.vector_store import build_vector_store


def make_pdf(*, encrypted: bool = False) -> bytes:
    """Make a two-page text PDF for loader tests."""
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for text in ("First page", "Second page"):
        page = writer.add_blank_page(width=200, height=200)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 10 150 Td ({text}) Tj ET".encode("ascii"))
        page.replace_contents(stream)
    if encrypted:
        writer.encrypt("test-password")
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class DocumentLoadingTests(TestCase):
    def test_text_preserves_upload_name_and_cleans_up(self):
        with patch.object(document_loader, "TextLoader", wraps=document_loader.TextLoader) as loader:
            document, = load_documents("../example.TXT", b"\xef\xbb\xbfTravel policy")
            temporary_file = Path(loader.call_args.args[0])
        self.assertEqual(document.page_content, "Travel policy")
        self.assertEqual(document.metadata["source"], "example.TXT")
        self.assertEqual(document.metadata["filename"], "example.TXT")
        self.assertEqual(len(document.metadata["document_id"]), 64)
        self.assertFalse(temporary_file.exists())

    def test_pdf_preserves_page_numbers_and_original_source(self):
        documents = load_documents("policy.pdf", make_pdf())
        self.assertEqual([doc.page_content.strip() for doc in documents], ["First page", "Second page"])
        self.assertEqual([doc.metadata["page_number"] for doc in documents], [1, 2])
        self.assertTrue(all(doc.metadata["source"] == "policy.pdf" for doc in documents))

    def test_encrypted_pdf_has_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "unencrypted PDF"):
            load_documents("policy.pdf", make_pdf(encrypted=True))

    def test_invalid_text_has_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            load_documents("policy.txt", b"\xff")


class ChunkingTests(TestCase):
    def test_chunk_size_overlap_and_metadata(self):
        metadata = {"filename": "policy.pdf", "source": "policy.pdf", "page_number": 2}
        documents = [Document(page_content="abcdefghijklmnopqrst", metadata=metadata)]
        chunks = split_documents(documents, chunk_size=10, chunk_overlap=3)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.page_content) <= 10 for chunk in chunks))
        self.assertEqual(chunks[0].page_content[-3:], chunks[1].page_content[:3])
        self.assertTrue(all(
            all(chunk.metadata[key] == value for key, value in metadata.items()) for chunk in chunks
        ))


class FixedEmbeddings(Embeddings):
    """Deterministic vectors for ranking documents without an API."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = {"travel": [2.0, 0.0], "expenses": [2.0, 2.0], "leave": [-1.0, 0.0]}
        return [vectors[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [3.0, 0.0]


class RetrievalTests(TestCase):
    def setUp(self):
        chunks = [
            Document(page_content=topic, metadata={"filename": "policy.pdf", "page_number": page})
            for page, topic in enumerate(("leave", "travel", "expenses"), 1)
        ]
        self.store = build_vector_store(chunks, FixedEmbeddings())
        self.hybrid_index = build_hybrid_index(chunks, FixedEmbeddings())

    def test_ranks_by_cosine_and_preserves_page_metadata(self):
        matches = retrieve_chunks(self.store, "Who approves travel?", top_k=2)
        self.assertEqual([doc.page_content for doc, _ in matches], ["travel", "expenses"])
        self.assertEqual(matches[0][0].metadata["page_number"], 2)
        self.assertAlmostEqual(matches[0][1], 1.0)
        self.assertAlmostEqual(matches[1][1], 2 ** -0.5)

    def test_similarity_cutoff(self):
        matches = retrieve_chunks(self.store, "travel", min_similarity=0.9)
        self.assertEqual([doc.page_content for doc, _ in matches], ["travel"])

    def test_fusion_accumulates_both_ranks_without_duplicate_results(self):
        matches = retrieve_hybrid_chunks(self.hybrid_index, "EXPENSES?")
        self.assertEqual([doc.page_content for doc, _ in matches], ["expenses", "travel", "leave"])
        self.assertAlmostEqual(matches[0][1], 1 / 62 + 1 / 61)
        self.assertEqual(matches[0][0].metadata["page_number"], 3)

    def test_keyword_only_match_can_survive_vector_cutoff(self):
        matches = retrieve_hybrid_chunks(self.hybrid_index, "leave", min_similarity=0.9)
        self.assertEqual([doc.page_content for doc, _ in matches], ["travel", "leave"])

    def test_query_without_keyword_matches_keeps_vector_order(self):
        matches = retrieve_hybrid_chunks(self.hybrid_index, "unmatched", top_k=2)
        self.assertEqual([doc.page_content for doc, _ in matches], ["travel", "expenses"])

    def test_identical_text_on_different_pages_keeps_separate_citations(self):
        chunks = [
            Document(page_content="travel", metadata={"page_number": page})
            for page in (2, 5)
        ]
        index = build_hybrid_index(chunks, FixedEmbeddings())
        matches = retrieve_hybrid_chunks(index, "travel")
        self.assertEqual({doc.metadata["page_number"] for doc, _ in matches}, {2, 5})

    @patch("backend.rag.rag_chain.rerank_chunks", side_effect=lambda question, candidates:
           rerank_chunks(question, candidates, enabled=False))
    def test_chain_passes_citation_locations_and_rejects_unknown_labels(self, _rerank):
        def reply(prompt):
            self.assertIn("[1] policy.pdf, page 2", prompt.to_string())
            return "See the travel policy [1]."

        with patch("backend.rag.rag_chain.create_llm", return_value=RunnableLambda(reply)):
            answer, excerpts = answer_question("What is covered?", self.hybrid_index)
        self.assertEqual(answer, "See the travel policy [1].")
        self.assertEqual(excerpts[0].page_number, 2)

        with patch("backend.rag.rag_chain.create_llm", return_value=RunnableLambda(lambda _: "Claim [99]")):
            answer, _ = answer_question("What is covered?", self.hybrid_index)
        self.assertEqual(answer, NO_EVIDENCE)
