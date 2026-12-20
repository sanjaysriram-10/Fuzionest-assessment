"""PDF loading, page-number detection and text cleaning."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from .config import PDF_PATH, DocumentNotFoundError


@dataclass
class PageText:
    pdf_page: int               # 1-based page index inside the working PDF
    policy_page: int | None     # printed page number, None if not reliably found
    text: str                   # cleaned text (printed page-number line removed)


_PAGE_LINE = re.compile(r"^(?:page\s*)?(\d{1,3})(?:\s*(?:of|/)\s*\d{1,3})?$", re.I)


def detect_policy_page(text: str) -> tuple[int | None, str]:
    """Find a printed page number on its own line near the top or bottom of the page.

    Returns (page_number_or_None, text_without_that_line).
    """
    lines = [ln.rstrip() for ln in text.splitlines()]
    non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
    if not non_empty:
        return None, text
    candidates = non_empty[-3:][::-1] + non_empty[:2]  # footer first, then header
    for idx in candidates:
        m = _PAGE_LINE.match(lines[idx].strip())
        if m:
            number = int(m.group(1))
            del lines[idx]
            return number, "\n".join(lines)
    return None, text


def clean_text(text: str) -> str:
    """Normalise whitespace but keep line breaks (needed for heading detection)."""
    text = text.replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"-\n(?=[a-z])", "", text)       # re-join words hyphenated at line end
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pages(pdf_path: Path = PDF_PATH) -> list[PageText]:
    """Extract and clean text page by page."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise DocumentNotFoundError(
            f"Policy PDF not found at: {pdf_path}\n"
            "Place the 4-page Leave Policy PDF at documents/hr_policy.pdf "
            "(see README, step 'Prepare the PDF') and run again."
        )
    reader = PdfReader(str(pdf_path))
    pages: list[PageText] = []
    for i, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        policy_page, without_number = detect_policy_page(clean_text(raw))
        pages.append(PageText(i, policy_page, clean_text(without_number)))
    if not any(p.text for p in pages):
        raise ValueError(
            "No text could be extracted from the PDF (it may be a scanned image)."
        )
    return pages
