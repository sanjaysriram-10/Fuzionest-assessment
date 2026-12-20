"""Sentence-aware chunking with page and section metadata."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .config import (
    CHUNK_MAX_TOKENS, CHUNK_OVERLAP_TOKENS,
    DOCUMENT_TITLE, SECTION_NAME,
)
from .document_loader import PageText


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source_document: str
    pdf_page: int
    policy_page: int | None
    section: str

    @property
    def page_label(self) -> str:
        if self.policy_page is not None:
            return f"p. {self.policy_page}"
        return f"working PDF p. {self.pdf_page}"   # never invent a printed page

    @property
    def citation(self) -> str:
        return f"[{DOCUMENT_TITLE}, {SECTION_NAME}, {self.page_label}]"

    def metadata(self) -> dict:
        # ChromaDB metadata cannot hold None, so 0 means "printed page unknown".
        return {
            "source_document": self.source_document,
            "pdf_page": self.pdf_page,
            "policy_page": self.policy_page if self.policy_page is not None else 0,
            "page_label": self.page_label,
            "citation": self.citation,
            "section": self.section,
            "chunk_id": self.chunk_id,
        }


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~1.3 tokens per word) - avoids loading a tokenizer."""
    return int(len(text.split()) * 1.3) + 1


_NUMBERED = re.compile(r"^(\d+(\.\d+)*[.)]?|[A-Z][.)]|[IVX]+[.)])\s+\S")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


def is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 80 or line.endswith((".", ",", ";")):
        return False
    letters = [c for c in line if c.isalpha()]
    if len(letters) >= 3 and line.isupper():
        return True
    if _NUMBERED.match(line) and len(line.split()) <= 10:
        return True
    return line.endswith(":") and len(line.split()) <= 8


def _units_for_page(page: PageText, section: str) -> tuple[list[tuple[str, str]], str]:
    """Split a page into (sentence_or_heading, section) units."""
    units: list[tuple[str, str]] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            joined = " ".join(paragraph)
            for sent in _SENTENCE_SPLIT.split(joined):
                if sent.strip():
                    units.append((sent.strip(), section))
            paragraph.clear()

    for line in page.text.splitlines():
        if not line.strip():
            flush()
        elif is_heading(line):
            flush()
            section = line.strip().rstrip(":")
            units.append((line.strip(), section))
        else:
            paragraph.append(line.strip())
    flush()
    return units, section


def chunk_pages(pages: list[PageText]) -> list[Chunk]:
    """Pack sentences of each page into ~500-token chunks with ~75-token overlap."""
    chunks: list[Chunk] = []
    section = SECTION_NAME
    for page in pages:
        units, section = _units_for_page(page, section)
        current: list[tuple[str, str]] = []
        size = 0
        carried = 0            # units at the start of `current` copied from previous chunk

        def emit() -> None:
            text = "\n".join(u for u, _ in current)
            chunks.append(Chunk(
                chunk_id=f"chunk_{len(chunks) + 1:03d}", text=text,
                source_document=DOCUMENT_TITLE, pdf_page=page.pdf_page,
                policy_page=page.policy_page, section=current[-1][1] if current else section,
            ))

        for unit in units:
            tokens = estimate_tokens(unit[0])
            if current and len(current) > carried and size + tokens > CHUNK_MAX_TOKENS:
                emit()
                # overlap: reuse trailing sentences up to the overlap budget
                tail: list[tuple[str, str]] = []
                tail_size = 0
                for prev in reversed(current):
                    t = estimate_tokens(prev[0])
                    if tail_size + t > CHUNK_OVERLAP_TOKENS:
                        break
                    tail.insert(0, prev)
                    tail_size += t
                if tail_size + tokens > CHUNK_MAX_TOKENS:
                    tail, tail_size = [], 0
                current, size, carried = tail, tail_size, len(tail)
            current.append(unit)
            size += tokens
        if len(current) > carried:
            emit()
    return chunks
