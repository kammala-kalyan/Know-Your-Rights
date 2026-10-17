"""
document_loader.py
------------------
Recursively loads supported documents from the data directory and splits them
into chunks with domain/source metadata.

Supported types:
  - .pdf (via PyMuPDF)
  - .txt, .md (plain text)

Chunking (legal / practical guides):
  - Target: 500 words per chunk, 100 words overlap (within 300–800 word policy).
  - Paragraph-first (\n\n), then line breaks (\n), then sentence boundaries.
  - Avoid splitting mid-sentence when possible; oversized segments use word windows.
  - Very short documents (e.g. small guides) stay one chunk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from docx import Document

import fitz  # PyMuPDF

from app.core.config import settings
from app.services.ocr_service import ocr_image, ocr_pdf_if_needed
from app.services.statute_chunker import chunk_statute


# Word-based chunking (requirements: 500 words, 100 overlap; keep between 300–800)
CHUNK_WORDS = 500
OVERLAP_WORDS = 100

# Single-chunk threshold: practical guides under this size stay one chunk
SMALL_DOC_MAX_WORDS = 500


@dataclass(frozen=True)
class DocChunk:
    domain: str
    source: str
    text: str
    act: str = ""
    section: str = ""


# Short act names used in citations such as [BNS s.303]
_ACT_NAMES = (
    ("special marriage", "SMA"),
    ("code on wages", "COW"),
    ("social security", "COSS"),
    ("industrial relations", "IRC"),
    ("data protection", "DPDP"),
    ("karnataka rent", "KRA"),
    ("model_tenancy", "MTA"),
    ("model tenancy", "MTA"),
    ("senior citizens", "MWPSC"),
    ("scheduled castes", "SCST"),
    ("real estate", "RERA"),
    ("protection of civil rights", "PCRA"),
    ("sakshya", "BSA"),
    ("contract", "ICA"),
    ("transfer", "TPA"),
    ("negotiable", "NIA"),
    ("hindu succession", "HSA"),
    ("marriage", "HMA"),
    ("legal services", "LSAA"),
    ("right to information", "RTI"),
    ("bharatiya nagarik suraksha", "BNSS"),
    ("bns", "BNS"),
    ("evidence act", "IEA"),
    ("consumer protection", "CPA"),
    ("information technology", "ITA"),
    ("motor vehicles", "MVA"),
    ("protection of children", "POCSO"),
    ("protection of women from domestic", "DVA"),
    ("sexual harassment of women", "POSH"),
    ("constituition", "CONST"),
    ("constitution", "CONST"),
)
_STATUTE_DOMAINS = {"criminal_law", "special_laws", "citizen_rights"}


def act_code(filename: str) -> str:
    low = filename.lower()
    for key, code in _ACT_NAMES:
        if key in low:
            return code
    return ""


_SUPPORTED_EXTS = {
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".png",
    ".jpg",
    ".jpeg",
}

# Sentence split: period / exclamation / question followed by whitespace
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Collapse excessive blank lines but keep paragraph structure for first split
_PARA_SPLIT = re.compile(r"\n\s*\n+")


def iter_supported_files(data_dir: Path) -> Iterable[Path]:
    if not data_dir.exists():
        return []

    for path in data_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in _SUPPORTED_EXTS:
            yield path


def _domain_for_file(path: Path, data_dir: Path) -> str:
    parent = path.parent.name.strip()

    if parent:
        return parent

    return data_dir.name or "data"


def _read_pdf(path: Path) -> str:
    """
    Extract text from a PDF using PyMuPDF.

    If the PDF contains little or no usable text, fall back to
    IndicOCR for scanned/image-based PDFs.
    """
    doc = fitz.open(str(path))

    try:
        extracted_text = "\n".join(
            page.get_text()
            for page in doc
        )
    finally:
        doc.close()

    return ocr_pdf_if_needed(
        path,
        extracted_text,
    )


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_docx(path: Path) -> str:
    document = Document(str(path))

    paragraphs = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    return "\n\n".join(paragraphs)


def read_file_text(path: Path) -> str:
    ext = path.suffix.lower()

    if ext == ".pdf":
        return _read_pdf(path)

    if ext == ".docx":
        return _read_docx(path)

    if ext in {".txt", ".md"}:
        return _read_text(path)

    if ext in {".png", ".jpg", ".jpeg"}:
        return ocr_image(path)

    raise ValueError(f"Unsupported file type: {path}")

def _word_count(text: str) -> int:
    if not text or not text.strip():
        return 0

    return len(text.split())


def _clean_paragraph_text(para: str) -> str:
    """Clean extra spaces inside a paragraph block (single paragraph string)."""
    return " ".join(para.split()).strip()


def _normalize_paragraph_block(raw: str) -> str:
    """
    Trim and normalize spaces per line; keep single newlines inside the block
    (headings + following lines stay grouped for line-based splitting).
    """
    raw = raw.replace("\r\n", "\n").replace("\r", "\n").strip()

    if not raw:
        return ""

    lines = []

    for line in raw.split("\n"):
        line = " ".join(line.split())

        if line:
            lines.append(line)

    return "\n".join(lines)


def _split_long_sentence(
    sentence: str,
    max_words: int,
    overlap: int,
) -> list[str]:
    """Rare case: one sentence exceeds max_words — split by words with overlap."""
    words = sentence.split()

    if len(words) <= max_words:
        return [" ".join(words)] if words else []

    out: list[str] = []

    step = max(1, max_words - overlap)
    i = 0

    while i < len(words):
        chunk = words[i : i + max_words]
        out.append(" ".join(chunk))

        i += step

        if i >= len(words):
            break

    return out


def _split_by_sentences(text: str) -> list[str]:
    parts = _SENTENCE_SPLIT.split(text.strip())

    return [p.strip() for p in parts if p.strip()]


def _segment_block(block: str) -> list[str]:
    """
    Split one text block until each piece is at most CHUNK_WORDS words.
    Prefer sentence boundaries; if needed, word windows.
    """
    block = block.strip()

    if not block:
        return []

    if _word_count(block) <= CHUNK_WORDS:
        return [_clean_paragraph_text(block)]

    sentences = _split_by_sentences(block)

    if len(sentences) <= 1:
        return _split_long_sentence(
            block,
            CHUNK_WORDS,
            OVERLAP_WORDS,
        )

    segs: list[str] = []

    for s in sentences:
        if _word_count(s) <= CHUNK_WORDS:
            segs.append(_clean_paragraph_text(s))
        else:
            segs.extend(
                _split_long_sentence(
                    s,
                    CHUNK_WORDS,
                    OVERLAP_WORDS,
                )
            )

    return segs


def _segment_paragraph(para: str) -> list[str]:
    """
    1) Paragraph small enough → one segment (headings stay with following body if same para).
    2) Large paragraph: split by single newlines (lines).
    3) Still large: sentence split, then word windows if needed.
    """
    para = para.strip()

    if not para:
        return []

    if _word_count(para) <= CHUNK_WORDS:
        return [_clean_paragraph_text(para)]

    lines = [
        ln.strip()
        for ln in para.split("\n")
        if ln.strip()
    ]

    if len(lines) > 1:
        out: list[str] = []

        for ln in lines:
            out.extend(_segment_block(ln))

        return out

    return _segment_block(para)


def _hierarchical_segments(full_text: str) -> list[str]:
    """
    1) Split by \\n\\n → paragraphs (keeps heading lines as their own paragraph when separated).
    2) Per paragraph: subdivide if too large.
    """
    full_text = full_text.replace(
        "\r\n",
        "\n",
    ).replace(
        "\r",
        "\n",
    )

    if not full_text.strip():
        return []

    paragraphs = [
        _normalize_paragraph_block(p)
        for p in _PARA_SPLIT.split(full_text)
        if p.strip()
    ]

    if not paragraphs:
        paragraphs = [
            _normalize_paragraph_block(full_text)
        ]

    segments: list[str] = []

    for p in paragraphs:
        segments.extend(_segment_paragraph(p))

    return [s for s in segments if s]


def _window_chunks(words: list[str]) -> list[str]:
    """
    Sliding windows of CHUNK_WORDS with OVERLAP_WORDS overlap.
    When not at end of document, try to end the window after a sentence-ending token
    (word ending in . ! ?) so we avoid cutting mid-sentence when possible.
    """
    if not words:
        return []

    if len(words) <= CHUNK_WORDS:
        return [" ".join(words)]

    chunks: list[str] = []

    start = 0
    n = len(words)

    while start < n:
        end = min(start + CHUNK_WORDS, n)
        window_words = words[start:end]

        # Prefer ending at a sentence boundary in the last ~150 words of the window
        if end < n and len(window_words) > 50:
            lo = max(
                0,
                len(window_words) - 150,
            )

            def _sentence_end_word(w: str) -> bool:
                t = w

                while t and t[-1] in "\"'’”)]}>»":
                    t = t[:-1]

                return bool(t) and t[-1] in ".!?"

            for j in range(
                len(window_words) - 1,
                lo - 1,
                -1,
            ):
                if _sentence_end_word(window_words[j]):
                    window_words = words[
                        start : start + j + 1
                    ]

                    end = start + j + 1
                    break

        chunk_text = " ".join(window_words).strip()

        if chunk_text:
            chunks.append(chunk_text)

        if end >= n:
            break

        next_start = end - OVERLAP_WORDS

        if next_start <= start:
            next_start = start + max(
                1,
                CHUNK_WORDS - OVERLAP_WORDS,
            )

        start = next_start

        if start >= n:
            break

    return chunks


def _merge_segments_to_chunks(
    segments: list[str],
) -> list[str]:
    """
    Pack segments into ~CHUNK_WORDS chunks with overlap, respecting segment boundaries.
    """
    if not segments:
        return []

    # Join with paragraph breaks so headings stay visually grouped in chunk text
    full = "\n\n".join(segments)

    words = full.split()

    if len(words) <= CHUNK_WORDS:
        return [full.strip()]

    return _window_chunks(words)


def _split_document_text(text: str) -> list[str]:
    """
    Full pipeline: clean → hierarchical segments → small-doc rule → chunk windows.
    """
    text = text.replace(
        "\r\n",
        "\n",
    ).replace(
        "\r",
        "\n",
    )

    segments = _hierarchical_segments(text)

    if not segments:
        return []

    total_words = sum(
        _word_count(s)
        for s in segments
    )

    if total_words <= SMALL_DOC_MAX_WORDS:
        # Practical guides / short notices: one chunk
        return [
            "\n\n".join(segments).strip()
        ]

    return _merge_segments_to_chunks(segments)


def load_data_dir_chunks(
    data_dir: Path,
    exclude: tuple[str, ...] = (),
) -> list[DocChunk]:
    """
    Recursively loads all supported files from data_dir and returns a flat list of chunks.

    Each chunk includes:
      - domain: parent folder name
      - source: file name
      - text: chunk text

    Files whose name contains any string in ``exclude`` (case-insensitive) are skipped,
    e.g. a repealed Act that a newer Act replaces.
    """
    chunks: list[DocChunk] = []
    exclude_low = tuple(e.lower() for e in exclude)

    for path in iter_supported_files(data_dir):
        if any(e in path.name.lower() for e in exclude_low):
            continue
        text = read_file_text(path)

        domain = _domain_for_file(
            path,
            data_dir,
        )

        source = path.name

        code = act_code(source)
        if (
            settings.chunking_mode == "statute"
            and path.suffix.lower() == ".pdf"
            and code
        ):
            sec_chunks = chunk_statute(text)
            if sec_chunks:
                for sc in sec_chunks:
                    chunks.append(
                        DocChunk(
                            domain=domain,
                            source=source,
                            text=f"[{code} s.{sc.section}] {sc.text}",
                            act=code,
                            section=sc.section,
                        )
                    )
                continue

        for piece in _split_document_text(text):
            piece = piece.strip()

            if piece:
                chunks.append(
                    DocChunk(
                        domain=domain,
                        source=source,
                        text=piece,
                    )
                )

    return chunks