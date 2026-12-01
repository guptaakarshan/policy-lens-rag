"""Clean extracted policy lines before section detection and indexing."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil

from langchain_core.documents import Document

from backend.rag.document_loader import TextLine, document_lines

PAGE_LABEL = re.compile(r"(?:(page)\s+)?[–—-]?\s*(\d+)(?:\s*(?:of|/)\s*\d+)?\s*[–—-]?", re.I)
CONTENTS = re.compile(r"(?:table\s+of\s+)?contents(?:\s*\(?continued\)?)?\s*:?", re.I)
LEADER_ENTRY = re.compile(r"^.+?(?:[.\u2026·]{2,}|[ \t]{2,})\s*(?:\d+|[ivxlcdm]+)$", re.I)
PLAIN_ENTRY = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?\s+)?[A-Z][^.!?;]{1,90}\s+\d+$")
NUMBERED = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?\s+|(?:chapter|section)\s+\d)", re.I)


@dataclass(frozen=True)
class RemovedLine:
    """A source line removed from the indexed text."""

    kind: str
    text: str
    page: int | None


@dataclass
class PreprocessedDocument:
    """Clean lines, document title, and a record of removed material."""

    lines: list[TextLine]
    title: str | None
    removed: list[RemovedLine]


def normalized(text: str) -> str:
    """Normalize spacing and case without masking distinct policy numbers."""
    return " ".join(text.casefold().split())


def margin(line: TextLine) -> str | None:
    """Identify narrow page margins using normalized PyMuPDF coordinates."""
    if line.bounds is None or line.table:
        return None
    if line.bounds[3] <= 0.10:
        return "header"
    if line.bounds[1] >= 0.90:
        return "footer"
    return None


def contents_entries(lines: list[TextLine], removed: dict[int, str]) -> None:
    """Remove runs of contents entries only after an explicit contents label."""
    active = False
    for index, line in enumerate(lines):
        if index in removed or not line.text:
            continue
        if line.table:
            active = False
            continue
        if CONTENTS.fullmatch(line.text):
            active = True
            continue
        if not active:
            continue
        entries = []
        strong = False
        position = index
        while position < len(lines):
            candidate = lines[position]
            current = position
            position += 1
            if current in removed or not candidate.text:
                continue
            if candidate.table or CONTENTS.fullmatch(candidate.text):
                break
            leader = LEADER_ENTRY.fullmatch(candidate.text)
            if not leader and position < len(lines) and candidate.bounds:
                label = lines[position]
                if (
                    position not in removed and label.bounds and not label.table
                    and candidate.page == label.page and re.fullmatch(r"\d+", label.text)
                    and abs(candidate.bounds[3] - label.bounds[3]) < 0.008
                    and label.bounds[0] - candidate.bounds[2] > 0.035
                    and candidate.text[-1:] not in ".!?;"
                ):
                    entries.extend((current, position))
                    position += 1
                    continue
            if not leader and not PLAIN_ENTRY.fullmatch(candidate.text):
                break
            strong |= bool(leader)
            entries.append(current)
        entries_count = sum(not lines[pos].text.isdecimal() for pos in entries)
        if strong or entries_count >= 2:
            for position in entries:
                removed[position] = "contents entry"
        else:
            active = False

    # Remove a contents label only when its following run was confirmed.
    for index, line in enumerate(lines):
        if not CONTENTS.fullmatch(line.text) or line.table:
            continue
        following = next((
            position for position in range(index + 1, len(lines))
            if lines[position].text and removed.get(position) not in {"header", "footer", "page number", "document title"}
        ), None)
        if following is not None and removed.get(following) == "contents entry":
            removed[index] = "contents label"


def preprocess_documents(documents: list[Document]) -> PreprocessedDocument:
    """Suppress verified page furniture and navigation while retaining body lines."""
    lines = [line for document in documents for line in document_lines(document)]
    page_count = len({line.page for line in lines if line.page is not None})
    threshold = max(2, ceil(page_count * 0.4))
    groups: dict[tuple, list[tuple[int, TextLine]]] = defaultdict(list)
    removed: dict[int, str] = {}
    for index, line in enumerate(lines):
        zone = margin(line)
        if zone is None:
            continue
        left, top, right, bottom = line.bounds
        label = PAGE_LABEL.fullmatch(line.text)
        if label:
            # Varying page labels must progress with the PDF page index.
            if label[1]:
                removed[index] = "page number"
            key = (zone, "page", int(label[2]) - line.page, round((left + right) * 5))
        elif (
            len(line.text) <= 140 and not NUMBERED.match(line.text)
            and not re.search(r"\b(?:must|shall|should|required)\b", line.text, re.I)
        ):
            key = (zone, normalized(line.text))
        else:
            continue
        groups[key].append((index, line))

    repeated_headers = []
    for key, occurrences in groups.items():
        # Require a stable vertical position and repetition on distinct pages.
        positions = [line.bounds[1] for _, line in occurrences]
        if len({line.page for _, line in occurrences}) < threshold or max(positions) - min(positions) > 0.035:
            continue
        if len(key) > 2:
            kind = "page number"
        else:
            kind = key[0]
            if kind == "header":
                repeated_headers.append(occurrences[0][1])
        for index, _ in occurrences:
            removed[index] = kind

    title = next((
        str(document.metadata["title"]).strip() for document in documents
        if str(document.metadata.get("title") or "").strip().casefold() not in {"", "untitled"}
    ), None)
    if not title and repeated_headers:
        sizes = Counter(line.size for line in lines if line.size and margin(line) is None)
        body_size = sizes.most_common(1)[0][0] if sizes else 0
        titles = [
            line for line in repeated_headers
            if len(line.text.split()) >= 2 and not NUMBERED.match(line.text)
            and not CONTENTS.fullmatch(line.text) and (line.bold or line.size > body_size)
        ]
        if titles:
            title = max(titles, key=lambda line: line.size).text
    if title:
        first_page = next((line.page for line in lines if line.page is not None), None)
        for index, line in enumerate(lines):
            if line.table or line.bounds is None or normalized(line.text) != normalized(title):
                continue
            if margin(line) == "header" or (
                line.page == first_page and line.bounds[1] < 0.20 and line.bold and line.starts_block
            ):
                removed.setdefault(index, "document title")

    contents_entries(lines, removed)
    return PreprocessedDocument(
        [line for index, line in enumerate(lines) if index not in removed],
        title,
        [RemovedLine(kind, lines[index].text, lines[index].page) for index, kind in sorted(removed.items())],
    )

