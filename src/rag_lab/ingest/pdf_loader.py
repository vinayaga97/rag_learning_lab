"""Ingest layer: PDFs on disk → list[Page].

The text extraction backend is selectable via `parser=` because different
parsers produce materially different text (RAG_LESSONS.md Lesson 8) — line
breaks, two-column ordering, and table/equation handling all vary, which ripples
through chunking and embedding. Default stays `pypdf` to preserve behavior.
"""

from __future__ import annotations

import glob

from rag_lab.types import Page

PARSERS = ("pypdf", "pymupdf", "pdfplumber")


def _extract_pypdf(path: str) -> list[tuple[int, str]]:
    from pypdf import PdfReader

    reader = PdfReader(path)
    return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def _extract_pymupdf(path: str) -> list[tuple[int, str]]:
    import fitz

    doc = fitz.open(path)
    try:
        return [(i, doc[i].get_text() or "") for i in range(len(doc))]
    finally:
        doc.close()


def _extract_pdfplumber(path: str) -> list[tuple[int, str]]:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return [(i, page.extract_text() or "") for i, page in enumerate(pdf.pages)]


_EXTRACTORS = {
    "pypdf": _extract_pypdf,
    "pymupdf": _extract_pymupdf,
    "pdfplumber": _extract_pdfplumber,
}


def load_pdf(path: str, parser: str = "pypdf") -> list[Page]:
    try:
        extractor = _EXTRACTORS[parser]
    except KeyError:
        raise ValueError(f"unknown parser {parser!r}; choose from {PARSERS}")

    pages: list[Page] = []
    for i, text in extractor(path):
        if text and text.strip():
            pages.append({"page_content": text, "metadata": {"source": path, "page": i}})
    return pages


def load_all_pdfs(folder: str, parser: str = "pypdf") -> list[Page]:
    docs: list[Page] = []
    for path in sorted(glob.glob(f"{folder}/*.pdf")):
        docs.extend(load_pdf(path, parser=parser))
    return docs
