"""Read uploaded PDFs and UTF-8 text files as LangChain documents."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from threading import Lock

import pymupdf
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError


_pdf_layout_lock = Lock()


@dataclass(frozen=True)
class TextLine:
    """A source line and the formatting available for heading detection."""

    text: str
    page: int | None
    size: float = 0
    bold: bool = False
    starts_block: bool = False
    ends_block: bool = False
    gap_before: float = 0
    indented: bool = False
    bounds: tuple[float, float, float, float] | None = None
    table: bool = False


def table_rows(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Locate ruled table rows without relying on table extraction for text."""
    try:
        return [pymupdf.Rect(row.bbox) for table in page.find_tables().tables for row in table.rows]
    except (RuntimeError, ValueError):
        return []


def pdf_layout(content: bytes) -> dict[int, list[TextLine]]:
    """Read formatting and reading order with PyMuPDF, excluding image blocks."""
    result = {}
    try:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            for number, page in enumerate(pdf, 1):
                lines = []
                previous_bottom = None
                rows = table_rows(page)
                row_cells: dict[int, list[tuple[float, TextLine]]] = {}
                blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES, sort=True)["blocks"]
                left_margin = min((block["bbox"][0] for block in blocks if block.get("lines")), default=0)
                for block in blocks:
                    block_lines = block.get("lines", [])
                    for position, line in enumerate(block_lines):
                        spans = [span for span in line["spans"] if span["text"].strip()]
                        if not spans:
                            continue
                        text = "".join(span["text"] for span in line["spans"]).strip()
                        dominant = max(spans, key=lambda span: len(span["text"].strip()))
                        left, top, right, bottom = line["bbox"]
                        gap = top - previous_bottom if previous_bottom is not None else 0
                        point = pymupdf.Point((left + right) / 2, (top + bottom) / 2)
                        row = next((i for i, bounds in enumerate(rows) if point in bounds), None)
                        item = TextLine(
                            text, number, dominant["size"],
                            bool(dominant["flags"] & pymupdf.TEXT_FONT_BOLD),
                            position == 0, position == len(block_lines) - 1, gap,
                            left - left_margin > dominant["size"],
                            (left / page.rect.width, top / page.rect.height,
                             right / page.rect.width, bottom / page.rect.height),
                            row is not None,
                        )
                        if row is None:
                            lines.append(item)
                        else:
                            row_cells.setdefault(row, []).append((left, item))
                        previous_bottom = bottom
                for cells in row_cells.values():
                    items = [cell for _, cell in sorted(cells, key=lambda pair: pair[0])]
                    first = items[0]
                    lines.append(TextLine(
                        "    ".join(cell.text for cell in items), number, first.size,
                        starts_block=False, bounds=first.bounds, table=True,
                    ))
                if row_cells:
                    lines.sort(key=lambda item: (item.bounds[1], item.bounds[0]))
                result[number] = lines
    except (pymupdf.FileDataError, RuntimeError):
        return {}
    return result


def document_lines(document: Document) -> list[TextLine]:
    """Use formatted lines when their text agrees with the canonical page."""
    page = document.metadata.get("page_number")
    formatted = document.metadata.get("layout_lines", [])
    if formatted and Counter(" ".join(line.text for line in formatted).split()) == Counter(document.page_content.split()):
        return formatted
    return [
        TextLine(line.strip(), page, indented=line.startswith(("  ", "\t")))
        for line in document.page_content.splitlines()
    ]


def load_documents(filename: str, content: bytes) -> list[Document]:
    """Extract text and attach the original filename and one-based PDF page."""
    name = PureWindowsPath(filename).name
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise ValueError("Upload a PDF or UTF-8 text file.")

    try:
        with TemporaryDirectory() as directory:
            path = Path(directory) / f"upload{suffix}"
            path.write_bytes(content)
            if suffix == ".pdf":
                if PdfReader(BytesIO(content)).is_encrypted:
                    raise ValueError("Upload an unencrypted PDF.")
                documents = PyPDFLoader(str(path), mode="page").load()
            else:
                documents = TextLoader(str(path), encoding="utf-8-sig").load()
    except PyPdfError as exc:
        raise ValueError("Could not read this PDF. Upload a valid, unencrypted PDF.") from exc
    except RuntimeError as exc:
        if isinstance(exc.__cause__, UnicodeDecodeError):
            raise ValueError("Save the text file as UTF-8 and upload it again.") from exc
        raise
    except OSError as exc:
        raise ValueError("Could not read the upload. Try uploading the file again.") from exc

    layout = {}
    if suffix == ".pdf":
        # PyMuPDF does not support simultaneous calls from multiple threads.
        with _pdf_layout_lock:
            layout = pdf_layout(content)
    document_id = sha256(content).hexdigest()
    extracted = []
    for document in documents:
        if not document.page_content.strip():
            continue
        document.metadata.update(source=name, filename=name, document_id=document_id)
        if suffix == ".pdf":
            document.metadata["page_number"] = document.metadata["page"] + 1
            document.metadata["layout_lines"] = layout.get(document.metadata["page_number"], [])
        extracted.append(document)
    if not extracted:
        raise ValueError("No extractable text found. Scanned PDFs need OCR first.")
    return extracted
