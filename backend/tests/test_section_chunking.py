"""Tests for heading detection, section boundaries, and source attribution."""

from io import BytesIO
from unittest import TestCase

import pymupdf
from pypdf import PdfWriter

from backend.rag.chunking import ChunkingSettings, chunk_documents
from backend.rag.document_loader import load_documents
from backend.rag.rag_chain import SourceExcerpt


def make_layout_pdf(body_size: int = 13) -> bytes:
    """Generate a PDF with relative heading sizes and a section across two pages."""
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 75), "CHAPTER 2", fontsize=body_size * 1.7, fontname="hebo")
        page.insert_text((60, 110), "General Eligibility", fontsize=body_size * 1.4, fontname="hebo")
        page.insert_text((60, 150), "Employees qualify after completing their probationary period.", fontsize=body_size)
        page.insert_text((60, 180), "1. Submit the request", fontsize=body_size)
        page.insert_text((60, 201), "2. Notify the duty manager", fontsize=body_size)
        page.insert_text((290, 800), "1", fontsize=body_size)
        page = pdf.new_page()
        page.insert_text((60, 75), "An exception applies to emergency leave on the second page.", fontsize=body_size)
        return pdf.tobytes()


def chunk_text(text: str, **settings):
    """Use the same TXT ingestion path as an upload."""
    return chunk_documents(load_documents("policy.txt", text.encode()), ChunkingSettings(**settings))


class SectionChunkingTests(TestCase):
    def test_numbered_hierarchy_and_parent_introduction(self):
        result = chunk_text(
            "Effective April 1.\n\n1. Leave Policy\nParent introduction remains here.\n"
            "\n1.1 Casual Leave\nGeneral casual leave rules.\n"
            "\n1.1.1 Eligibility Criteria\nEmployees must complete probation.\n"
            "\n2. Travel Policy\nTravel requires approval."
        )
        self.assertEqual([heading.level for heading in result.headings], [1, 2, 3, 1])
        chunk = next(chunk for chunk in result.chunks if chunk.metadata["section_number"] == "1.1.1")
        self.assertTrue(chunk.page_content.startswith("1. Leave Policy > 1.1 Casual Leave > 1.1.1 Eligibility Criteria\n\n"))
        self.assertEqual(chunk.metadata["main_heading"], "1. Leave Policy")
        self.assertEqual(chunk.metadata["subheading"], "1.1.1 Eligibility Criteria")
        self.assertEqual(len(chunk.metadata["heading_hierarchy"]), 3)
        self.assertEqual(len({chunk.metadata["chunk_id"] for chunk in result.chunks}), len(result.chunks))
        self.assertEqual(chunk.id, chunk.metadata["chunk_id"])
        corpus = "\n".join(chunk.page_content for chunk in result.chunks)
        self.assertIn("Effective April 1.", corpus)
        self.assertIn("Parent introduction remains here.", corpus)
        self.assertNotIn("Travel requires approval.", chunk.page_content)

    def test_unnumbered_markdown_and_named_headings(self):
        result = chunk_text(
            "General Eligibility\n\nEmployees must apply.\n\n"
            "CHAPTER 2\n\nSECTION 1\nEmployees must obtain permission.\n\n"
            "## Records\nKeep copies of all permits."
        )
        self.assertEqual([h.line.text for h in result.headings], [
            "General Eligibility", "CHAPTER 2", "SECTION 1", "## Records",
        ])
        self.assertIn("CHAPTER 2 > SECTION 1", result.chunks[-2].page_content)

    def test_list_items_page_numbers_and_paragraphs_are_not_headings(self):
        text = (
            "Follow these instructions.\n\n1. Submit the leave request\n"
            "2. Attach supporting records\n\n3) Claims and Forms\n\n"
            "• Contact your supervisor\nPage 3 of 8\nSection 1 applies to contractors\n"
            "Employees must upload a copy."
        )
        result = chunk_text(text)
        self.assertTrue(result.fallback_used)
        self.assertFalse(result.headings)
        self.assertEqual(result.chunks[0].page_content, text)

    def test_sections_stay_intact_and_hierarchy_setting_is_respected(self):
        text = "1. Leave Policy\n\n1.1 Sick Leave\nYou receive 15 days annually."
        first = chunk_text(text)
        second = chunk_text(text)
        self.assertEqual(len(first.chunks), 1)
        self.assertEqual(first.chunks[0].id, second.chunks[0].id)
        leaf_only = chunk_text(text, preserve_hierarchy=False)
        self.assertEqual(len(leaf_only.chunks), 2)
        self.assertTrue(leaf_only.chunks[-1].page_content.startswith("1.1 Sick Leave\n\n"))
        self.assertEqual(leaf_only.chunks[-1].metadata["heading_hierarchy"], ["1. Leave Policy", "1.1 Sick Leave"])

    def test_oversized_section_has_overlap_and_keeps_all_body_characters(self):
        body = "abcdefghijklmnopqrstuvwxyz" * 5
        result = chunk_text("1. Leave\n" + body + "\n\n2. Travel\nForms are required.", chunk_size=50, chunk_overlap=8)
        leave = [chunk for chunk in result.chunks if chunk.metadata["section_number"] == "1"]
        parts = [chunk.page_content.split("\n\n", 1)[1] for chunk in leave]
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(chunk.page_content) <= 50 for chunk in result.chunks))
        self.assertTrue(all(previous[-8:] == current[:8] for previous, current in zip(parts, parts[1:])))
        self.assertEqual(parts[0] + "".join(part[8:] for part in parts[1:]), body)
        self.assertEqual([chunk.metadata["chunk_index"] for chunk in leave], list(range(len(leave))))
        self.assertNotIn("Forms are required.", leave[-1].page_content)

    def test_pdf_layout_and_cross_page_citation(self):
        for body_size in (9, 15):
            with self.subTest(body_size=body_size):
                docs = load_documents("policy.pdf", make_layout_pdf(body_size))
                result = chunk_documents(docs, ChunkingSettings())
                self.assertEqual([h.line.text for h in result.headings], ["CHAPTER 2", "General Eligibility"])
                chunk, = result.chunks
                self.assertEqual((chunk.metadata["start_page"], chunk.metadata["end_page"]), (1, 2))
                self.assertIn("1. Submit the request", chunk.page_content)
                self.assertIn("An exception applies", chunk.page_content)
                self.assertNotIn("layout_lines", chunk.metadata)
                self.assertEqual(SourceExcerpt("policy.pdf", 1, chunk.page_content, 0.1, 2).location, "policy.pdf, pages 1–2")
                split = chunk_documents(docs, ChunkingSettings(chunk_size=115, chunk_overlap=0))
                exception = next(c for c in split.chunks if "An exception applies" in c.page_content)
                self.assertEqual((exception.metadata["start_page"], exception.metadata["end_page"]), (2, 2))

    def test_normal_mode_and_unreliable_heading_fallback(self):
        normal = chunk_text("1. Leave Policy\nRule text.", section_aware=False)
        self.assertFalse(normal.fallback_used)
        self.assertEqual(normal.chunks[0].metadata["chunking_strategy"], "normal_recursive")
        fallback = chunk_text("1. Extremely Long Heading For Policy\nRule text.", chunk_size=20, chunk_overlap=3)
        self.assertTrue(fallback.fallback_used)
        self.assertTrue(all(len(chunk.page_content) <= 20 for chunk in fallback.chunks))
        self.assertTrue(all(chunk.metadata["chunking_strategy"] == "recursive_fallback" for chunk in fallback.chunks))

    def test_blank_pdf_page_is_rejected(self):
        writer = PdfWriter()
        writer.add_blank_page(100, 100)
        buffer = BytesIO()
        writer.write(buffer)
        with self.assertRaisesRegex(ValueError, "No extractable text"):
            load_documents("blank.pdf", buffer.getvalue())

