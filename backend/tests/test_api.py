"""Exercise HTTP routes using real local indexes and deterministic model doubles."""

from uuid import uuid4
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda
from openai import OpenAIError

from backend.main import create_app
from backend.rag.reranker import rerank_chunks
from test_section_chunking import make_layout_pdf


class FixedEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class PolicyApiTests(TestCase):
    def setUp(self):
        self.client = TestClient(create_app())
        self.addCleanup(self.client.close)

    def upload(self, name="policy.txt", text=b"Travel requires manager approval."):
        return self.client.post("/api/documents/upload", files={"file": (name, text)})

    def test_health_docs_and_cors(self):
        self.assertEqual(self.client.get("/api/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/docs").status_code, 200)
        self.assertEqual(len(self.client.get("/openapi.json").json()["paths"]), 7)
        response = self.client.options("/api/chat", headers={
            "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
        })
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")

    def test_document_lifecycle_and_independent_questions(self):
        llm = Mock(side_effect=[
            "A manager approves travel [1].", "Insufficient evidence [999].",
        ])
        with patch("backend.rag.rag_chain.create_embeddings", return_value=FixedEmbeddings()) as embeddings, patch(
            "backend.rag.rag_chain.rerank_chunks",
            side_effect=lambda question, rows: rerank_chunks(question, rows, enabled=False),
        ), patch("backend.rag.rag_chain.create_llm", return_value=RunnableLambda(llm)):
            first = self.upload()
            second = self.upload("leave.txt", b"Leave requires director approval.")
            duplicate = self.upload()
            for response in (first, second, duplicate):
                self.assertEqual(response.status_code, 201, response.text)
            travel, leave, duplicate_id = [
                response.json()["document_id"] for response in (first, second, duplicate)
            ]
            self.assertEqual(len({travel, leave, duplicate_id}), 3)
            self.assertEqual(len(self.client.get("/api/documents").json()), 3)
            self.assertEqual(self.client.get(f"/api/documents/{travel}").json(), first.json())

            chunks = self.client.get(f"/api/documents/{travel}/chunks").json()
            self.assertEqual(chunks["chunks"][0]["metadata"]["document_id"], travel)
            question = {"document_id": travel, "question": "Who approves travel?"}
            search = self.client.post("/api/search", json=question)
            self.assertEqual(search.status_code, 200, search.text)
            self.assertIn("Travel", search.json()["chunks"][0]["text"])
            llm.assert_not_called()

            answer = self.client.post("/api/chat", json=question)
            self.assertEqual(answer.status_code, 200, answer.text)
            self.assertEqual(answer.json()["citations"][0]["number"], 1)
            self.assertEqual(answer.json()["citations"][0]["filename"], "policy.txt")
            self.assertIsNone(answer.json()["citations"][0]["page_number"])
            followup = self.client.post("/api/chat", json={**question, "question": "What about Friday?"})
            self.assertEqual(followup.status_code, 200, followup.text)
            self.assertEqual(followup.json()["citations"], [])
            followup_prompt = llm.call_args.args[0].to_string()
            self.assertIn("What about Friday?", followup_prompt)
            self.assertNotIn("Who approves travel?", followup_prompt)
            self.assertNotIn("A manager approves travel", followup_prompt)

            other_search = self.client.post("/api/search", json={**question, "document_id": leave})
            self.assertEqual(other_search.status_code, 200)
            self.assertIn("Leave", other_search.json()["chunks"][0]["text"])
            self.assertEqual(embeddings.call_count, 3)

        self.assertEqual(self.client.delete(f"/api/documents/{travel}").status_code, 204)
        self.assertEqual(self.client.get(f"/api/documents/{travel}").status_code, 404)
        self.assertEqual(self.client.get(f"/api/documents/{travel}/chunks").status_code, 404)
        self.assertEqual(self.client.delete(f"/api/documents/{travel}").status_code, 404)
        for route in ("chat", "search"):
            self.assertEqual(self.client.post(f"/api/{route}", json=question).status_code, 404)

    def test_validation_and_upstream_failure(self):
        self.assertEqual(self.upload("policy.csv").status_code, 415)
        self.assertEqual(self.upload("policy.pdf", b"invalid PDF").status_code, 422)
        self.assertEqual(self.upload("policy.pdf", b"%PDF-1.7\nbroken").status_code, 422)
        self.assertEqual(self.upload(text=b"\xff").status_code, 422)
        self.assertEqual(self.upload(text=b" ").status_code, 422)
        with patch("backend.services.document_service.MAX_UPLOAD_BYTES", 2):
            self.assertEqual(self.upload().status_code, 413)
        self.assertEqual(self.client.get("/api/documents/invalid-id").status_code, 422)
        blank = {"document_id": str(uuid4()), "question": " "}
        self.assertEqual(self.client.post("/api/chat", json=blank).status_code, 422)
        self.assertEqual(self.client.post("/api/chat", json={
            **blank, "question": "valid", "history": [],
        }).status_code, 422)
        with patch("backend.rag.rag_chain.create_embeddings", side_effect=OpenAIError("private details")):
            response = self.upload()
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("private details", response.text)
        self.assertEqual(self.client.get("/api/documents").json(), [])

    def test_pdf_page_ranges_in_citations(self):
        with patch("backend.rag.rag_chain.create_embeddings", return_value=FixedEmbeddings()), patch(
            "backend.rag.rag_chain.rerank_chunks",
            side_effect=lambda question, rows: rerank_chunks(question, rows, enabled=False),
        ), patch("backend.rag.rag_chain.create_llm", return_value=RunnableLambda(lambda _: "Rule [1].")):
            uploaded = self.upload("policy.pdf", make_layout_pdf())
            self.assertEqual(uploaded.status_code, 201, uploaded.text)
            response = self.client.post("/api/chat", json={
                "document_id": uploaded.json()["document_id"], "question": "What is the rule?",
            })
            self.assertEqual(response.status_code, 200, response.text)
            citation = response.json()["citations"][0]
            self.assertEqual((citation["page_number"], citation["end_page"]), (1, 2))
