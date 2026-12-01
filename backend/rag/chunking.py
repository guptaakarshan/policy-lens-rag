"""Split policy sections while tracking the pages that contributed text."""

from dataclasses import dataclass, field
from hashlib import sha256

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import CHUNK_OVERLAP, CHUNK_SIZE, PRESERVE_HEADING_HIERARCHY, SECTION_AWARE_CHUNKING
from backend.rag.document_loader import TextLine, document_lines
from backend.rag.preprocessing import RemovedLine, preprocess_documents
from backend.rag.section_detector import Heading, Section, detect_sections


@dataclass(frozen=True)
class ChunkingSettings:
    """Settings used both to build chunks and to identify the active index."""

    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    section_aware: bool = SECTION_AWARE_CHUNKING
    preserve_hierarchy: bool = PRESERVE_HEADING_HIERARCHY
    preprocess: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Chunk overlap must be nonnegative and smaller than the chunk size.")


@dataclass
class ChunkingResult:
    """Chunks and diagnostics collected during preparation."""

    chunks: list[Document]
    headings: list[Heading]
    fallback_used: bool
    removed: list[RemovedLine] = field(default_factory=list)
    hierarchy: list[list[str]] = field(default_factory=list)


def section_body(lines: list[TextLine]) -> tuple[str, list[tuple[int, int, int]]]:
    """Join source lines and record character ranges associated with each page."""
    parts = []
    ranges = []
    offset = 0
    previous = None
    for line in lines:
        if not line.text:
            previous = line
            continue
        if parts and previous is not None:
            separator = "\n\n" if not previous.text or line.starts_block or line.page != previous.page else "\n"
            parts.append(separator)
            offset += len(separator)
        parts.append(line.text)
        end = offset + len(line.text)
        if line.page is not None:
            if ranges and ranges[-1][2] == line.page:
                ranges[-1] = (ranges[-1][0], end, line.page)
            else:
                ranges.append((offset, end, line.page))
        offset = end
        previous = line
    return "".join(parts), ranges


def heading_prefix(section: Section, settings: ChunkingSettings) -> str:
    """Format the complete path or the immediate heading for display and search."""
    headings = section.headings if settings.preserve_hierarchy else section.headings[-1:]
    return " > ".join(heading.line.text for heading in headings)


def split_body(
    text: str, budget: int, overlap: int, require_exact_offsets: bool = False,
) -> list[tuple[int, str]] | None:
    """Split at paragraph, line, sentence and word boundaries, tracking offsets."""
    if len(text) <= budget:
        return [(len(text) - len(text.lstrip()), text.strip())]
    overlap = min(overlap, budget - 1)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=budget,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
        keep_separator="end",
        strip_whitespace=False,
    )
    pieces = []
    previous_end = 0
    for raw in splitter.split_text(text):
        start = 0
        if require_exact_offsets:
            lower = max(0, previous_end - overlap, previous_end - len(raw) + 1)
            upper = previous_end + len(raw)
            start = text.find(raw, lower, upper)
            if start == -1 or text.find(raw, start + 1, upper) != -1:
                return None
            previous_end = start + len(raw)
        if raw.strip():
            pieces.append((start + len(raw) - len(raw.lstrip()), raw.strip()))
    return pieces


def make_chunks(
    text: str, ranges: list[tuple[int, int, int]], section: Section, section_index: int,
    source: dict, settings: ChunkingSettings, strategy: str,
) -> list[Document]:
    """Add heading context and assign deterministic IDs and source page ranges."""
    path = [heading.line.text for heading in section.headings]
    heading = section.headings[-1] if section.headings else None
    prefix = heading_prefix(section, settings)
    separator = "\n\n" if prefix and text.strip() else ""
    budget = settings.chunk_size - len(prefix) - len(separator)
    pieces = split_body(text, budget, settings.chunk_overlap, len(ranges) > 1) if text.strip() else [(0, "")]
    if pieces is None:
        # Repeated text can make overlap offsets ambiguous. Keep page citations exact
        # by splitting the same section at page boundaries in that case.
        pieces = [
            (start + offset, body)
            for start, end, _ in ranges
            for offset, body in (split_body(text[start:end], budget, settings.chunk_overlap) or [])
        ]
    chunks = []
    for chunk_index, (offset, body) in enumerate(pieces):
        content = prefix + separator + body
        if not content:
            continue
        pages = [page for start, end, page in ranges if start < offset + len(body) and end > offset]
        if body and len(ranges) == 1:
            pages = [ranges[0][2]]
        if not body and heading and heading.line.page is not None:
            pages = [heading.line.page]
        first, last = (pages[0], pages[-1]) if pages else (None, None)
        identity = (
            source["document_id"], source.get("filename"), settings, strategy,
            section_index, chunk_index, first, last, content,
        )
        chunk_id = sha256(repr(identity).encode("utf-8")).hexdigest()
        metadata = {
            **source,
            "chunk_id": chunk_id,
            "main_heading": path[0] if path else None,
            "subheading": path[-1] if len(path) > 1 else None,
            "heading_hierarchy": path,
            "section_number": heading.number if heading else None,
            "page_number": first,
            "start_page": first,
            "end_page": last,
            "chunk_index": chunk_index,
            "chunking_strategy": strategy,
        }
        chunks.append(Document(id=chunk_id, page_content=content, metadata=metadata))
    return chunks


def chunk_documents(documents: list[Document], settings: ChunkingSettings) -> ChunkingResult:
    """Chunk a single upload by logical sections, falling back to page-local recursion."""
    if not documents:
        return ChunkingResult([], [], settings.section_aware)
    document_id = documents[0].metadata.get("document_id") or sha256(
        "\0".join(page.page_content for page in documents).encode("utf-8")
    ).hexdigest()
    source = {
        key: value for key, value in documents[0].metadata.items()
        if key not in {"layout_lines", "page", "page_label", "page_number"}
    }
    source["document_id"] = document_id
    headings = []
    removed = []
    hierarchy = []
    cleaned_pages: dict[int | None, list[TextLine]] = {}
    if settings.section_aware:
        if settings.preprocess:
            cleaned = preprocess_documents(documents)
            lines, removed = cleaned.lines, cleaned.removed
            if cleaned.title:
                source["document_title"] = cleaned.title
            if removed:
                for line in lines:
                    cleaned_pages.setdefault(line.page, []).append(line)
        else:
            lines = [line for document in documents for line in document_lines(document)]
        sections, headings = detect_sections(lines)
        hierarchy = [[heading.line.text for heading in section.headings] for section in sections if section.headings]
        if headings and all(
            len(heading_prefix(section, settings)) + 2 < settings.chunk_size
            for section in sections
        ):
            chunks = []
            for index, section in enumerate(sections):
                text, ranges = section_body(section.lines)
                if not text.strip() and settings.preserve_hierarchy and index + 1 < len(sections):
                    next_path = sections[index + 1].headings
                    if len(next_path) > len(section.headings) and next_path[:len(section.headings)] == section.headings:
                        continue  # The heading is already present in its child's prefix.
                chunks.extend(make_chunks(
                    text, ranges, section, index, source, settings, "section_aware_recursive",
                ))
            return ChunkingResult(chunks, headings, False, removed, hierarchy)

    chunks = []
    strategy = "recursive_fallback" if settings.section_aware else "normal_recursive"
    for index, document in enumerate(documents):
        page = document.metadata.get("page_number")
        if removed:
            text, ranges = section_body(cleaned_pages.get(page, []))
        else:
            text = document.page_content
            ranges = [(0, len(text), page)] if page is not None else []
        chunks.extend(make_chunks(text, ranges, Section(()), index, source, settings, strategy))
    return ChunkingResult(chunks, headings, settings.section_aware, removed, hierarchy)


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Return chunks with the configured default strategy."""
    return chunk_documents(documents, ChunkingSettings(chunk_size, chunk_overlap)).chunks

