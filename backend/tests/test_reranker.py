"""Isolated tests for local reranking and its integration with the RAG chain."""

from threading import Lock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from backend.rag.rag_chain import answer_question
from backend.rag.reranker import _cached_cross_encoder, load_cross_encoder, rerank_chunks


class RerankingTests(TestCase):
    def setUp(self):
        self.candidates = [
            (Document(id=str(i), page_content=f"Chunk {i}", metadata={
                "filename": "policy.pdf", "page_number": i + 1,
                "end_page": i + 2, "heading_hierarchy": ["Travel policy"],
            }), 1 / (61 + i))
            for i in range(12)
        ]

    def test_one_batch_reorders_candidates_and_preserves_source_metadata(self):
        model = Mock()
        model.predict.return_value = list(range(12))
        with patch("backend.rag.reranker.load_cross_encoder", return_value=(model, Lock(), None)), patch(
            "backend.rag.rag_chain.retrieve_hybrid_chunks", return_value=self.candidates
        ) as retrieve, patch(
            "backend.rag.rag_chain.create_llm", return_value=RunnableLambda(self.cited_reply)
        ):
            answer, sources = answer_question("Who approves?", Mock())

        self.assertEqual(retrieve.call_args.kwargs, {"top_k": 12, "candidate_count": 12})
        model.predict.assert_called_once_with(
            [("Who approves?", doc.page_content) for doc, _ in self.candidates],
            batch_size=16, show_progress_bar=False,
        )
        self.assertEqual(answer, "See [1].")
        self.assertEqual([source.text for source in sources], ["Chunk 11", "Chunk 10", "Chunk 9", "Chunk 8"])
        self.assertEqual(sources[0].rrf_score, self.candidates[-1][1])

    def cited_reply(self, prompt):
        self.assertIn("[1] policy.pdf, pages 12–13\nChunk 11", prompt.to_string())
        return "See [1]."

    def test_fallback_for_model_loading_and_bad_scores(self):
        with patch("backend.rag.reranker.load_cross_encoder", return_value=(None, Lock(), "OSError")):
            failed = rerank_chunks("question", self.candidates)
        self.assertIn("initialization failed", failed.status)
        self.assertEqual([row.rrf_rank for row in failed.selected], [1, 2, 3, 4])

        model = Mock()
        model.predict.return_value = [float("nan")] * len(self.candidates)
        with patch("backend.rag.reranker.load_cross_encoder", return_value=(model, Lock(), None)):
            failed = rerank_chunks("question", self.candidates)
        self.assertIn("scoring failed", failed.status)
        self.assertIs(failed.selected[0].document, self.candidates[0][0])
        self.assertIsNone(failed.selected[0].cross_encoder_score)

    def test_ties_preserve_rrf_order_and_report_ranks(self):
        model = Mock()
        model.predict.return_value = [0] * 10 + [1, 1]
        with patch("backend.rag.reranker.load_cross_encoder", return_value=(model, Lock(), None)):
            result = rerank_chunks("question", self.candidates)
        self.assertEqual([row.rrf_rank for row in result.selected], [11, 12, 1, 2])
        self.assertEqual(result.selected[0].document.metadata["heading_hierarchy"], ["Travel policy"])
        self.assertEqual(result.selected[0].cross_encoder_score, 1.0)

    def test_empty_and_disabled_never_initialize_model(self):
        with patch("backend.rag.reranker.load_cross_encoder") as load:
            self.assertEqual(rerank_chunks("question", []).selected, [])
            self.assertEqual(rerank_chunks("question", self.candidates, enabled=False).status, "disabled")
        load.assert_not_called()

    def test_resource_reuses_model_and_sets_token_limit(self):
        encoder = Mock()
        module = SimpleNamespace(CrossEncoder=encoder)
        _cached_cross_encoder.cache_clear()
        try:
            with patch.dict("sys.modules", {"sentence_transformers": module}):
                first = load_cross_encoder("test-model")
                second = load_cross_encoder("test-model")
            self.assertIs(first[0], second[0])
            self.assertIs(first[1], second[1])
            encoder.assert_called_once_with("test-model", device="cpu", max_length=512)
        finally:
            _cached_cross_encoder.cache_clear()

