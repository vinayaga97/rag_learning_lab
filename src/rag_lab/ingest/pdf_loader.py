"""Ingest layer: PDFs on disk → list[Page]."""

from __future__ import annotations

import glob

from pypdf import PdfReader

from rag_lab.types import Page


def load_pdf(path: str) -> list[Page]:
    reader = PdfReader(path)
    pages: list[Page] = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append({"page_content": text, "metadata": {"source": path, "page": i}})
    return pages


def load_all_pdfs(folder: str) -> list[Page]:
    docs: list[Page] = []
    for path in sorted(glob.glob(f"{folder}/*.pdf")):
        docs.extend(load_pdf(path))
    return docs
