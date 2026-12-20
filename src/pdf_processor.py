"""PDF validation and text extraction (PyMuPDF). Keeps document name and page numbers."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field

import pymupdf

MIN_CHARS_PER_PAGE = 25  # below this a page is treated as image-only / scanned


class PDFError(Exception):
    """Base class for user-facing PDF problems."""


class InvalidPDFError(PDFError):
    pass


class FileTooLargeError(PDFError):
    pass


@dataclass
class PageText:
    page: int  # 1-based
    text: str


@dataclass
class ExtractedDocument:
    doc_id: str
    name: str
    total_pages: int
    pages: list[PageText]
    scanned_pages: list[int] = field(default_factory=list)
    needs_ocr: bool = False
    warnings: list[str] = field(default_factory=list)


def make_doc_id(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:12]


def validate_upload(name: str, data: bytes, max_mb: int) -> str:
    """Return the sanitised file name or raise a PDFError with a human-readable reason."""
    safe = os.path.basename(name or "").strip()
    if not safe.lower().endswith(".pdf"):
        raise InvalidPDFError(f"'{safe or name}' is not a .pdf file.")
    if not data:
        raise InvalidPDFError(f"'{safe}' is empty (0 bytes).")
    if len(data) > max_mb * 1024 * 1024:
        raise FileTooLargeError(f"'{safe}' is {len(data) / 1048576:.1f} MB; the limit is {max_mb} MB.")
    if b"%PDF" not in data[:1024]:
        raise InvalidPDFError(f"'{safe}' does not look like a PDF (missing %PDF header).")
    return safe


_PAGE_NUM_LINE = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*(/|of)\s*\d{1,4})?\s*$", re.I)


def clean_text(text: str) -> str:
    """Normalise extracted text: de-hyphenate, join wrapped lines, drop page-number lines."""
    if not text:
        return ""
    text = text.replace("\x00", " ").replace("\u00ad", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # hyphenation at line end
    lines = [ln for ln in text.splitlines() if not _PAGE_NUM_LINE.match(ln)]
    text = "\n".join(lines)
    text = re.sub(r"\n{2,}", "\u0001", text)  # paragraph breaks
    text = text.replace("\n", " ")
    text = text.replace("\u0001", "\n\n")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" ?\n\n ?", "\n\n", text)
    return text.strip()


def extract_pdf(name: str, data: bytes, max_mb: int = 25) -> ExtractedDocument:
    safe = validate_upload(name, data, max_mb)
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupt / not a PDF
        raise InvalidPDFError(f"'{safe}' could not be opened as a PDF ({exc}).") from exc
    try:
        if doc.needs_pass:
            raise InvalidPDFError(f"'{safe}' is password-protected; remove the password and re-upload.")
        if doc.page_count == 0:
            raise InvalidPDFError(f"'{safe}' has no pages.")
        pages: list[PageText] = []
        scanned: list[int] = []
        try:
            for i, page in enumerate(doc, start=1):
                text = clean_text(page.get_text("text", sort=True))
                if len(text) < MIN_CHARS_PER_PAGE:
                    scanned.append(i)
                else:
                    pages.append(PageText(page=i, text=text))
        except Exception as exc:
            raise InvalidPDFError(f"'{safe}' is damaged and text extraction failed ({exc}).") from exc
        total = doc.page_count
    finally:
        doc.close()

    result = ExtractedDocument(
        doc_id=make_doc_id(data), name=safe, total_pages=total, pages=pages, scanned_pages=scanned
    )
    if not pages:
        result.needs_ocr = True
        result.warnings.append(
            "No extractable text: this looks like a scanned/image-only PDF. OCR is required "
            "(for example `ocrmypdf input.pdf output.pdf`) before it can be searched."
        )
    elif scanned:
        result.warnings.append(
            f"{len(scanned)} of {total} pages have no extractable text (pages {_ranges(scanned)}) "
            "and were skipped; they may be scanned images that need OCR."
        )
    return result


def _ranges(nums: list[int]) -> str:
    out, start, prev = [], nums[0], nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        out.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = n
    out.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(out)
