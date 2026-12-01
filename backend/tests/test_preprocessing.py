"""Regression tests and an offline before/after PDF comparison."""

from unittest import TestCase

import pymupdf

from backend.rag.chunking import ChunkingSettings, chunk_documents
from backend.rag.document_loader import load_documents


def policy_pdf() -> bytes:
    """Create a policy with contents, recurring margins, and a continuing section."""
    with pymupdf.open() as pdf:
        pdf.set_metadata({"title": "Staff Travel Policy"})
        for index in range(1, 4):
            page = pdf.new_page()
            page.insert_text((60, 35), "Staff Travel Policy", fontsize=17, fontname="hebo")
            page.insert_text((60, 810), "Controlled Copy", fontsize=9)
            page.insert_text((300, 810), f"Page {index} of 3", fontsize=9)
            if index == 1:
                page.insert_text((60, 105), "Table of Contents", fontsize=18, fontname="hebo")
                page.insert_text((60, 135), "1. Travel Approval ........ 2")
                page.insert_text((60, 156), "1.1 Exceptions ........ 3")
            if index == 2:
                page.insert_text((60, 105), "1. Travel Approval", fontsize=15, fontname="hebo")
                page.insert_text((60, 145), "Department heads approve international travel.")
            if index == 3:
                page.insert_text((60, 105), "Written approval applies to remote employees as well.")
                page.insert_text((60, 155), "1.1 Exceptions", fontsize=14, fontname="hebo")
                page.insert_text((60, 198), "Emergency travel requires notice to the duty manager.")
                for x in (60, 200, 340):
                    page.draw_line((x, 240), (x, 300))
                for y in (240, 270, 300):
                    page.draw_line((60, y), (340, y))
                page.insert_text((70, 260), "Travel Type", fontname="hebo")
                page.insert_text((210, 260), "Notice Period", fontname="hebo")
                page.insert_text((70, 290), "Emergency")
                page.insert_text((210, 290), "24 hours")
        return pdf.tobytes()


class PreprocessingTests(TestCase):
    def test_pdf_before_after_and_cross_page_hierarchy(self):
        docs = load_documents("travel.pdf", policy_pdf())
        baseline = chunk_documents(docs, ChunkingSettings(preprocess=False))
        cleaned = chunk_documents(docs, ChunkingSettings())
        self.assertEqual(cleaned.hierarchy, [
            ["1. Travel Approval"], ["1. Travel Approval", "1.1 Exceptions"],
        ])
        self.assertEqual([line.kind for line in cleaned.removed].count("page number"), 3)
        self.assertEqual([line.kind for line in cleaned.removed].count("contents entry"), 2)
        self.assertEqual([line.kind for line in cleaned.removed].count("header"), 3)
        self.assertEqual([line.kind for line in cleaned.removed].count("footer"), 3)
        indexed = "\n".join(chunk.page_content for chunk in cleaned.chunks)
        for phrase in ("Staff Travel Policy", "Controlled Copy", "Table of Contents", "........"):
            self.assertNotIn(phrase, indexed)
            self.assertIn(phrase, "\n".join(chunk.page_content for chunk in baseline.chunks))
        approval = cleaned.chunks[0]
        self.assertEqual((approval.metadata["start_page"], approval.metadata["end_page"]), (2, 3))
        self.assertIn("remote employees", approval.page_content)
        self.assertEqual(approval.metadata["document_title"], "Staff Travel Policy")
        self.assertRegex(indexed, r"Emergency +24 hours")
        print(
            f"\nPDF before preprocessing: {len(baseline.headings)} headings, {len(baseline.chunks)} chunks; "
            f"after: {len(cleaned.headings)} headings, {len(cleaned.chunks)} chunks, "
            f"{len(cleaned.removed)} lines removed."
        )

    def test_toc_removed_even_when_cleaned_text_needs_fallback(self):
        text = ("Contents\nLeave Rules ........ 2\nTravel Rules ........ 4\n\n"
                "Employees must keep Form 4 as supporting evidence.")
        result = chunk_documents(load_documents("guide.txt", text.encode()), ChunkingSettings())
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.chunks[0].page_content, "Employees must keep Form 4 as supporting evidence.")

    def test_repeated_policy_content_is_retained_at_body_coordinates(self):
        with pymupdf.open() as pdf:
            for _ in range(2):
                page = pdf.new_page()
                page.insert_text((60, 100), "Annual Leave")
                page.insert_text((60, 135), "Employees must request approval before taking leave.")
            docs = load_documents("leave.pdf", pdf.tobytes())
        result = chunk_documents(docs, ChunkingSettings())
        self.assertFalse(result.removed)
        indexed = "\n".join(chunk.page_content for chunk in result.chunks)
        self.assertEqual(indexed.count("Employees must request approval"), 2)

