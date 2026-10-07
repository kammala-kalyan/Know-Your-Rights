"""
ocr_service.py
--------------
IndicOCR service for scanned PDFs and image-based documents.

Responsibilities:
- Load IndicOCR once and reuse the model.
- OCR individual image files.
- OCR scanned PDFs when normal PDF extraction is insufficient.
- Clean IndicOCR word-boundary markers from the output.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import fitz  # PyMuPDF
from huggingface_hub import snapshot_download

from app.core.config import settings


@lru_cache(maxsize=1)
def _get_ocr():
    """
    Load IndicOCR once and reuse the model.

    The OCR device is controlled through config:
    - cpu  -> normal development machine
    - cuda -> NVIDIA GPU machine
    """
    repo = snapshot_download("bodhan-ai/indic-ocr")

    if repo not in sys.path:
        sys.path.insert(0, repo)

    from indic_ocr import IndicOCR

    return IndicOCR.from_pretrained(
        repo,
        device=settings.ocr_device,
    )


def _clean_ocr_text(text: str) -> str:
    """
    Clean IndicOCR output for use by the RAG pipeline.
    """
    if not text:
        return ""

    text = text.replace("▁", " ")

    lines = []

    for line in text.splitlines():
        line = " ".join(line.split()).strip()

        if line:
            lines.append(line)

    return "\n".join(lines).strip()


def ocr_image(image_path: str | Path) -> str:
    """
    OCR a single image file using IndicOCR.
    """
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    ocr = _get_ocr()

    page = ocr.parse(str(image_path))
    markdown = page.get("markdown", "")

    return _clean_ocr_text(markdown)


def ocr_pdf(
    pdf_path: str | Path,
    dpi: int = 200,
) -> str:
    """
    OCR every page of a scanned/image-based PDF.
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    ocr = _get_ocr()
    doc = fitz.open(str(pdf_path))

    try:
        page_texts: list[str] = []

        zoom = dpi / 72
        matrix = fitz.Matrix(zoom, zoom)

        for page_number, pdf_page in enumerate(doc, start=1):
            pixmap = pdf_page.get_pixmap(
                matrix=matrix,
                alpha=False,
            )

            image_bytes = pixmap.tobytes("png")

            temp_image = pdf_path.parent / (
                f".ocr_page_{pdf_path.stem}_{page_number}.png"
            )

            try:
                temp_image.write_bytes(image_bytes)

                page = ocr.parse(str(temp_image))
                markdown = page.get("markdown", "")

                cleaned = _clean_ocr_text(markdown)

                if cleaned:
                    page_texts.append(cleaned)

            finally:
                if temp_image.exists():
                    temp_image.unlink()

        return "\n\n".join(page_texts).strip()

    finally:
        doc.close()


def ocr_pdf_if_needed(
    pdf_path: str | Path,
    extracted_text: str,
) -> str:
    """
    Use OCR only when normal PDF extraction produced
    little or no usable text.
    """
    extracted_text = extracted_text.strip()

    if len(extracted_text) >= settings.ocr_min_text_length:
        return extracted_text

    return ocr_pdf(pdf_path)