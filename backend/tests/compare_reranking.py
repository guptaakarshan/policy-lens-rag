"""Offline comparison of RRF and the real local cross-encoder."""

from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest import TestCase

from backend.config import RERANKER_MODEL, RETRIEVAL_CANDIDATES
from backend.rag.chunking import ChunkingSettings, chunk_documents
from backend.rag.document_loader import load_documents
from backend.rag.reranker import load_cross_encoder, rerank_chunks
from backend.rag.retriever import build_hybrid_index, retrieve_hybrid_chunks
from compare_chunking import TokenEmbeddings

SUPPLEMENT = (
    ("Meal Expenses", "Receipts must accompany meal expenses exceeding 25 dollars."),
    ("Hotel Expenses", "Accommodation claims must include an itemized hotel invoice."),
    ("Company Vehicles", "Report accidents involving fleet vehicles to the transport desk immediately."),
    ("Travel Advances", "Unused cash advances must be returned to Finance within ten business days."),
    ("Trip Cancellations", "Notify the booking desk as soon as a work trip is cancelled."),
    ("Passport Renewals", "Employees pay for renewals of their personal passports."),
    ("Mileage Reimbursement", "Personal vehicle mileage is reimbursed at 50 cents per mile."),
    ("Lost Payment Card", "Freeze a missing corporate card and notify the issuing bank immediately."),
    ("Vendor Payments", "Accounts payable releases supplier payments after invoice approval."),
    ("Taxi Expenses", "Keep the receipt for taxis between the airport and hotel."),
    ("International Visitors", "Foreign visitors must obtain a temporary badge from Reception."),
    ("Expense Audits", "Finance may request original receipts during an audit."),
)

QUESTIONS = (
    ("Who signs off on overseas work trips?", "1"),
    ("Who gives permission to travel within the country?", "2"),
    ("When do I need to file a claim after a business trip?", "3"),
    ("Do I need proof of purchase for a dinner costing thirty dollars?", "4"),
    ("How long do I have to repay leftover money advanced for a trip?", "7"),
    ("Where do I report a crash in a fleet car?", "6"),
    ("What should I do if my company credit card goes missing?", "11"),
    ("What is the rate for using my own car for work?", "10"),
)


class RerankingComparison(TestCase):
    def test_real_model_accuracy_and_latency(self):
        sample = Path(__file__).resolve().parents[2] / "sample_policy.txt"
        text = sample.read_text(encoding="utf-8")
        text += "\n\n" + "\n\n".join(
            f"{number}. {title}\n{body}" for number, (title, body) in enumerate(SUPPLEMENT, 4)
        )
        chunks = chunk_documents(load_documents(sample.name, text.encode()), ChunkingSettings()).chunks
        index = build_hybrid_index(chunks, TokenEmbeddings())
        started = perf_counter()
        model, _, error = load_cross_encoder(RERANKER_MODEL)
        self.assertIsNotNone(model, f"Local model initialization failed: {error}")
        initialization_ms = (perf_counter() - started) * 1000

        # Exercise real truncation with inputs larger than the model token budget.
        warmup = rerank_chunks("travel " * 700, [(chunks[1].model_copy(
            update={"page_content": "approval " * 800}), 1.0)])
        self.assertEqual(warmup.status, "reranked")

        rows = {False: [], True: []}
        for question, expected in QUESTIONS:
            for enabled in (False, True):
                started = perf_counter()
                candidates = retrieve_hybrid_chunks(index, question, top_k=RETRIEVAL_CANDIDATES)
                result = rerank_chunks(question, candidates, enabled=enabled)
                self.assertEqual(result.status, "reranked" if enabled else "disabled")
                elapsed_ms = (perf_counter() - started) * 1000
                rank = next((rank for rank, row in enumerate(result.selected, 1)
                             if row.document.metadata["section_number"] == expected), None)
                rows[enabled].append((rank, elapsed_ms, result.latency_ms))

        print(f"\n{len(chunks)} chunks, {len(QUESTIONS)} questions, model initialization {initialization_ms:.1f} ms")
        for enabled, observations in rows.items():
            ranks = [rank for rank, _, _ in observations]
            label = "RRF + cross-encoder" if enabled else "RRF"
            print(f"{label}: Hit@1={sum(rank == 1 for rank in ranks)}/{len(ranks)}, "
                  f"Hit@4={sum(rank is not None for rank in ranks)}/{len(ranks)}, "
                  f"MRR@4={mean(1/rank if rank else 0 for rank in ranks):.3f}, "
                  f"mean retrieval={mean(ms for _, ms, _ in observations):.2f} ms, "
                  f"mean reranking={mean(ms for _, _, ms in observations):.2f} ms")

