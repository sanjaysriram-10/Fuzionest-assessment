"""Create documents/hr_policy.pdf from the full BLDE HR policy PDF.

Usage (printed pages 33-36, auto-detected from page footers):
    python scripts/extract_leave_pages.py path/to/BLDEDU-Revised-HR-Policy-2020.pdf
If footers are not detectable, give physical page numbers explicitly (1-based):
    python scripts/extract_leave_pages.py full.pdf --pdf-start 38 --pdf-end 41
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.document_loader import clean_text, detect_policy_page  # noqa: E402
from src.config import PDF_PATH  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--printed-start", type=int, default=33)
    ap.add_argument("--printed-end", type=int, default=36)
    ap.add_argument("--pdf-start", type=int)
    ap.add_argument("--pdf-end", type=int)
    a = ap.parse_args()

    reader = PdfReader(a.source)
    mapping = {i: detect_policy_page(clean_text(p.extract_text() or ""))[0]
               for i, p in enumerate(reader.pages, start=1)}
    if a.pdf_start and a.pdf_end:
        wanted = list(range(a.pdf_start, a.pdf_end + 1))
    else:
        wanted = [i for i, n in mapping.items()
                  if n is not None and a.printed_start <= n <= a.printed_end]
    if len(wanted) != a.printed_end - a.printed_start + 1 and not a.pdf_start:
        sys.exit("Could not reliably match printed pages 33-36 from page footers.\n"
                 "Open the PDF, find the physical page numbers, and rerun with --pdf-start/--pdf-end.")
    writer = PdfWriter()
    for i in wanted:
        writer.add_page(reader.pages[i - 1])
        print(f"physical page {i} -> printed page {mapping[i]}")
    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PDF_PATH, "wb") as f:
        writer.write(f)
    print(f"Saved {len(wanted)} pages to {PDF_PATH}")


if __name__ == "__main__":
    main()
