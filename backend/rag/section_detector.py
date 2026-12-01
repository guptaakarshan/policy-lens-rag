"""Identify policy headings and organize their source lines into sections."""

import re
from dataclasses import dataclass, field
from statistics import median

from backend.rag.document_loader import TextLine

NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)(?:[.)])?\s+(.+)$")
NAMED = re.compile(r"^(chapter|section)\s+(\d+(?:\.\d+)*|[IVXLCDM]+)(?=$|[\s:.\-–—])", re.I)
MARKDOWN = re.compile(r"^(#{1,6})\s+(.+)$")
BULLET = re.compile(r"^(?:[-*•‣▪●–—]\s*|\([a-z0-9]+\)\s+|[a-z]\)\s+)", re.I)
BODY_WORDS = re.compile(
    r"^(?:submit|complete|obtain|contact|send|attach|notify|ensure|provide|include|review|sign|check|record|file|keep|enter)\s+"
    r"|\b(?:must|shall|should|will|are required to|is required to)\b", re.I
)
TITLE_WORDS = {"a", "an", "and", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}


@dataclass(frozen=True)
class Heading:
    """A detected heading and its logical level."""

    line: TextLine
    level: int
    number: str | None = None
    kind: str = "style"


@dataclass
class Section:
    """Source lines owned by one section, plus the full heading path."""

    headings: tuple[Heading, ...]
    lines: list[TextLine] = field(default_factory=list)


def body_font_size(lines: list[TextLine]) -> float:
    """Estimate the body style, weighting font sizes by their text coverage."""
    sizes = [
        line.size
        for line in lines
        if line.size
        for _ in range(max(1, len(line.text.split())))
    ]
    return median(sizes) if sizes else 0


def title_like(text: str) -> bool:
    """Recognize short title-case and uppercase headings for plain text."""
    words = re.findall(r"[^\W\d_]+", text)
    return bool(words) and all(
        word[0].isupper() or word.casefold() in TITLE_WORDS for word in words
    )


def detect_sections(lines: list[TextLine]) -> tuple[list[Section], list[Heading]]:
    """Detect boundaries conservatively and retain text before the first heading."""
    body_size = body_font_size(lines)
    # Assign relative ranks to larger font styles without using absolute sizes.
    sizes = sorted({round(line.size, 1) for line in lines if line.size > body_size * 1.12}, reverse=True)
    sections = [Section(())]
    headings = []
    parents: list[Heading] = []
    for index, line in enumerate(lines):
        before = index == 0 or not lines[index - 1].text or lines[index - 1].page != line.page
        after = index == len(lines) - 1 or not lines[index + 1].text or lines[index + 1].page != line.page
        in_chapter = any(parent.kind == "chapter" for parent in parents)
        heading = detect_heading(line, before, after, body_size, sizes, in_chapter, parents)
        if heading is None:
            sections[-1].lines.append(line)
            continue
        while parents and parents[-1].level >= heading.level:
            parents.pop()
        if heading.kind == "numbered":
            while parents and parents[-1].kind == "numbered" and not (
                heading.number or ""
            ).startswith(f"{parents[-1].number}."):
                parents.pop()
        parents.append(heading)
        headings.append(heading)
        sections.append(Section(tuple(parents)))
    return sections, headings


def detect_heading(
    line: TextLine, before: bool, after: bool, body_size: float,
    larger_sizes: list[float], in_chapter: bool, parents: list[Heading],
) -> Heading | None:
    """Combine numbering, conservative text cues, and relative PDF layout."""
    text = line.text
    if not text or line.table or BULLET.match(text):
        return None
    markdown = MARKDOWN.fullmatch(text)
    if markdown:
        return Heading(line, len(markdown[1]), kind="markdown")
    if len(text) > 120 or len(text.split()) > 14 or re.fullmatch(r"[\W\d]+", text):
        return None
    if re.fullmatch(r"(?:page\s+)?\d+(?:\s*(?:of|/)\s*\d+)?", text, re.I):
        return None

    larger = bool(body_size and line.size > body_size * 1.12)
    isolated = line.starts_block and (line.ends_block or line.gap_before > body_size / 2)
    styled = (larger or line.bold) and (isolated or (line.starts_block and before and after))
    named = NAMED.match(text)
    if named and not BODY_WORDS.search(text):
        suffix = text[named.end():].strip()
        if not suffix or styled or suffix.startswith((":", "-", "–", "—")) or title_like(suffix):
            kind, number = named[1].lower(), named[2]
            level = 1 if kind == "chapter" else len(number.split(".")) + int(in_chapter)
            return Heading(line, level, number, kind)

    numbered = NUMBERED.fullmatch(text)
    if numbered:
        number, title = numbered.groups()
        short_title = title[0].isupper() and len(title.split()) <= 8
        nested = any(parent.number == number.rpartition(".")[0] for parent in parents)
        textual_numbering = "." in number or text.startswith(f"{number}.")
        detached = before or after or (isolated and line.gap_before > body_size / 2)
        heading_shape = styled or (
            textual_numbering and not line.indented and (detached or nested) and short_title
        )
        if heading_shape and not title.endswith((".", "?", "!", ";", ":")) and not BODY_WORDS.search(title):
            return Heading(line, len(number.split(".")) + int(in_chapter), number, "numbered")
        return None

    if text.endswith((".", "?", "!", ";", ",")) or BODY_WORDS.search(text):
        return None
    if styled and (larger or title_like(text)):
        level = larger_sizes.index(round(line.size, 1)) + 1 if larger else len(larger_sizes) + 1
        return Heading(line, level)
    if not line.size and before and after and title_like(text.rstrip(":")):
        return Heading(line, 1)
    return None

