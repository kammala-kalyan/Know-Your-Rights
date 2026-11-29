"""
statute_chunker.py
------------------
Section-aware chunking for Indian statutes (E2).

Statute PDFs contain a table of contents, comparison tables and the real text,
and the same section number appears in several of them. The parser therefore:

  1. Finds lines that start a section ("303. Theft." / "303. (1) Whoever ...").
  2. Walks them in order and keeps a candidate only if its number follows the
     previous accepted one (n -> n+1, or n -> nA). A drop in numbering starts a
     new "run" (e.g. the body after the table of contents).
  3. For every section id, keeps the longest text found across all runs, so the
     body wins over a contents-page entry.

Sections longer than CHUNK_WORDS are split into overlapping windows that all keep
the same act/section metadata. Documents where fewer than MIN_SECTIONS sections are
found are reported as "not a statute" and the caller falls back to window chunking.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CHUNK_WORDS = 500
OVERLAP_WORDS = 100
MIN_SECTION_WORDS = 12
MIN_SECTIONS = 10

# A section starts at a line beginning with "<number>[letter]." then text or end of line.
_SECTION_START = re.compile(r"^\s*(?:\d{1,2}\[)?(\d{1,3})([A-Z]{0,2})\.\s*(.*)$")
# "14. Equality before law.—The State ..." (heading and text on one line, em-dash after it)
_STRONG_START = re.compile(
    r"^\s*(\d{1,3})([A-Z]{0,2})\.\s+[^\n]{2,200}?\.[—–�-]"
)
MIN_STRONG = 30
_SUFFIX_ORDER = lambda s: (len(s), s)  # "" < "A" < "B" < "AA"


@dataclass(frozen=True)
class SectionChunk:
    section: str
    text: str


MAX_JUMP = 3          # allow small gaps (omitted/repealed sections)
LOOKAHEAD = 80        # candidates examined after each candidate
MIN_CHAIN = 10        # shorter chains are footnote/page-number noise
CONTINUATION_MIN_WORDS = 40  # avg words per section for a run that continues the body


def _is_next(prev: tuple[int, str], cur: tuple[int, str]) -> bool:
    pn, ps = prev
    cn, cs = cur
    if cs == "" and pn < cn <= pn + MAX_JUMP:
        return True
    if cn == pn and _SUFFIX_ORDER(cs) > _SUFFIX_ORDER(ps):
        return True
    return False


def _longest_chain(cands: list[tuple[tuple[int, str], int]]) -> list[int]:
    """Indices (into cands) of the longest valid numbering chain."""
    n = len(cands)
    best = [1] * n
    back = [-1] * n
    for j in range(n):
        for i in range(max(0, j - LOOKAHEAD), j):
            if _is_next(cands[i][0], cands[j][0]) and best[i] + 1 > best[j]:
                best[j] = best[i] + 1
                back[j] = i
    if not best:
        return []
    j = max(range(n), key=lambda k: best[k])
    chain = []
    while j != -1:
        chain.append(j)
        j = back[j]
    return chain[::-1]


def _find_sections(lines: list[str]) -> dict[str, str]:
    cands: list[tuple[tuple[int, str], int]] = []
    strong: list[tuple[tuple[int, str], int]] = []
    for i, line in enumerate(lines):
        m = _SECTION_START.match(line)
        if m:
            cands.append(((int(m.group(1)), m.group(2)), i))
        m = _STRONG_START.match(line)
        if m:
            strong.append(((int(m.group(1)), m.group(2)), i))
    # Strong candidates ignore footnotes, schedule entries and contents pages, but they
    # miss statutes whose heading sits on its own line. Keep whichever finds more sections.
    weak_result = _sections_from(lines, cands)
    if len(strong) >= MIN_STRONG:
        strong_result = _sections_from(lines, strong)
        if len(strong_result) > len(weak_result):
            return strong_result
    return weak_result


def _sections_from(lines: list[str], cands: list[tuple[tuple[int, str], int]]) -> dict[str, str]:
    runs: list[dict[str, str]] = []
    first_line: dict[int, int] = {}  # id(run) -> line where the run starts
    last_line: dict[int, int] = {}   # id(run) -> line where the run's last section starts
    remaining = cands
    while remaining:
        chain = _longest_chain(remaining)
        if len(chain) < MIN_CHAIN:
            break
        run = [remaining[k] for k in chain]
        chain_set = set(chain)
        remaining = [c for k, c in enumerate(remaining) if k not in chain_set]
        secs: dict[str, str] = {}
        for k, ((num, suf), start) in enumerate(run):
            end = run[k + 1][1] if k + 1 < len(run) else min(len(lines), start + 400)
            body = " ".join(" ".join(lines[start:end]).split())
            if len(body.split()) >= MIN_SECTION_WORDS:
                secs[f"{num}{suf}"] = body
        runs.append(secs)
        first_line[id(secs)], last_line[id(secs)] = run[0][1], run[-1][1]

    if not runs:
        return {}

    # The main chain is the real body: it carries by far the most text. Contents pages
    # and comparison tables (e.g. IPC -> BNS) only fill gaps inside the body's id range.
    runs = [r for r in runs if r]
    if not runs:
        return {}
    main = max(runs, key=lambda r: sum(len(t.split()) for t in r.values()))
    max_id = max(_sort_key(k)[0] for k in main)
    best = dict(main)

    # A block of repealed sections ("76 to 123 - Repealed" in the Contract Act) breaks the
    # numbering chain, so the rest of the body becomes a separate run. Accept a run that
    # continues the body: it starts later in the document, its numbers start after the body's
    # last section, and its sections carry real text. Contents pages and comparison tables
    # (which precede the body, e.g. the IPC table in the BNS file) are therefore excluded.
    def avg_words(r: dict[str, str]) -> float:
        return sum(len(t.split()) for t in r.values()) / len(r)

    body_end = last_line[id(main)]
    for r in sorted((r for r in runs if r is not main), key=lambda r: first_line[id(r)]):
        ids = [_sort_key(k)[0] for k in r]
        if (first_line[id(r)] > body_end and min(ids) > max_id
                and avg_words(r) >= CONTINUATION_MIN_WORDS):
            best.update(r)
            max_id = max(ids)
            body_end = last_line[id(r)]

    for r in runs:
        if r is main:
            continue
        for sec, body in r.items():
            if sec not in best and _sort_key(sec)[0] <= max_id:
                best[sec] = body
    return best


def _window(words: list[str]) -> list[str]:
    if len(words) <= CHUNK_WORDS:
        return [" ".join(words)]
    out, start = [], 0
    step = CHUNK_WORDS - OVERLAP_WORDS
    while start < len(words):
        out.append(" ".join(words[start : start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):
            break
        start += step
    return out


_BILL_COMMENTARY = re.compile(r"STATEMENT\s+OF\s+OBJECTS\s+AND\s+REASONS", re.IGNORECASE)


def _sort_key(sec: str) -> tuple[int, str]:
    m = re.match(r"(\d+)(.*)", sec)
    return int(m.group(1)), m.group(2)


def chunk_statute(text: str) -> list[SectionChunk]:
    """Return section-level chunks, or [] if the text does not look like a statute."""
    # Gazette copies append the Bill's "Statement of Objects and Reasons" and "Notes on
    # Clauses" after the last section. It is not law, and the section finder would file it
    # under the last section number (e.g. "COW s.69"), so drop everything from that heading.
    # Only the last such heading, and only in the second half: some state Acts quote an
    # amending Act's statement near the start, before the sections.
    marks = list(_BILL_COMMENTARY.finditer(text))
    if marks and marks[-1].start() > len(text) // 2:
        text = text[: marks[-1].start()]
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    sections = _find_sections(lines)
    if len(sections) < MIN_SECTIONS:
        return []

    chunks: list[SectionChunk] = []
    for sec in sorted(sections, key=_sort_key):
        for piece in _window(sections[sec].split()):
            chunks.append(SectionChunk(section=sec, text=piece))
    return chunks
