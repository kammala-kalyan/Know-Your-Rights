"""
Legal-fidelity metrics for OCR output (revision 2, comment M3).

Character error rate hides the errors that matter most for legal text: a changed section
number or statutory term reads fluently and looks credible. For every statute page this
script reports, against the page's ground truth:

  number_recall     share of the reference's section/clause numbers (e.g. "303.", "(2)", "66C")
                    that the OCR reproduces (multiset match)
  spurious_numbers  numbers in the OCR that do not occur in the reference (substitutions such
                    as 79. -> 78. show up here)
  term_recall       share of statutory terms (LEGAL_TERMS, e.g. imprisonment, Commission,
                    cognizable) in the reference that the OCR reproduces, and term_substitutions,
                    terms the OCR introduces that the reference does not contain
  section_starts    precision / recall of section headings at line starts (the candidate rule of
                    the system's statute parser) in the OCR text against the reference, i.e.
                    whether an uploaded page would be indexed under the right section labels

  python research/eval/ocr/legal_fidelity.py            # synthetic set (set/manifest.jsonl)
  python research/eval/ocr/legal_fidelity.py --real     # real photos/scans (real/, see real/README.md)
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OCR = ROOT / "research" / "eval" / "ocr"

LEGAL_TERMS = """imprisonment fine offence offences punishable punished cognizable non-cognizable bailable
non-bailable magistrate court commission commissioner complaint complainant accused police officer
section sub-section clause provided proviso explanation illustration whoever shall may extend years
months rupees lakh crore conviction acquittal appeal warrant arrest custody bail surety summons
investigation inquiry trial evidence witness consumer district state national tribunal authority
government central notification penalty liable compensation damages contravention cheating theft
robbery murder hurt grievous woman child victim registration licence insurance vehicle electronic
record computer data intermediary mediation""".split()
_TERMS = {t.lower() for t in LEGAL_TERMS}
_NUM = re.compile(r"(?<![\w.])\(?(\d{1,3}[A-Z]{0,2})\)?(?=[.\s)\]—–-])")
_WORD = re.compile(r"[A-Za-z][A-Za-z-]+")


def numbers(t: str) -> Counter:
    return Counter(_NUM.findall(t))


def terms(t: str) -> Counter:
    return Counter(w.lower() for w in _WORD.findall(t) if w.lower() in _TERMS)


_HEAD = re.compile(r"^\s*(?:\d\[)?(\d{1,3}[A-Z]{0,2})\.\s*[\[(A-Z]", re.M)


def parsed_sections(t: str) -> set[str]:
    """Section headings at line starts ("303. Theft", "1[66C. ..."), the parser's candidate rule.
    The full numbering-chain parser needs ten or more sections, more than one page holds."""
    return set(_HEAD.findall(t))


def score(ref: str, hyp: str) -> dict:
    rn, hn = numbers(ref), numbers(hyp)
    rt, ht = terms(ref), terms(hyp)
    rs, hs = parsed_sections(ref), parsed_sections(hyp)
    return {
        "ref_numbers": sum(rn.values()),
        "number_recall": sum((rn & hn).values()) / max(1, sum(rn.values())),
        "spurious_numbers": sum((hn - rn).values()),
        "spurious_examples": sorted((hn - rn).elements())[:8],
        "term_recall": sum((rt & ht).values()) / max(1, sum(rt.values())),
        "term_substitutions": sum((ht - rt).values()),
        "ref_sections": len(rs),
        "section_recall": len(rs & hs) / len(rs) if rs else None,
        "section_precision": len(rs & hs) / len(hs) if hs else None,
        "spurious_sections": sorted(hs - rs),
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def summarise(rows: list[dict], key) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        out[g] = {"n": len(rs),
                  "number_recall": mean(r["number_recall"] for r in rs),
                  "spurious_numbers_per_page": mean(r["spurious_numbers"] for r in rs),
                  "pages_with_spurious_number": sum(r["spurious_numbers"] > 0 for r in rs),
                  "term_recall": mean(r["term_recall"] for r in rs),
                  "term_substitutions_per_page": mean(r["term_substitutions"] for r in rs),
                  "section_recall": mean(r["section_recall"] for r in rs),
                  "section_precision": mean(r["section_precision"] for r in rs),
                  "pages_with_wrong_section_label": sum(bool(r["spurious_sections"]) for r in rs)}
    return out


def synthetic() -> None:
    man = {m["id"]: m for m in map(json.loads, (OCR / "set" / "manifest.jsonl").read_text(encoding="utf-8").splitlines())}
    rows = []
    for o in map(json.loads, (OCR / "ocr_outputs.jsonl").read_text(encoding="utf-8").splitlines()):
        m = man[o["id"]]
        if m["part"] != "A":
            continue
        rows.append({"id": o["id"], "mode": m["mode"], **score(m["gt"], o["ocr"])})
    out = {"by_condition": summarise(rows, lambda r: r["mode"]),
           "pages": [{k: r[k] for k in ("id", "mode", "spurious_examples", "spurious_sections")} for r in rows
                     if r["spurious_numbers"] or r["spurious_sections"]]}
    (OCR / "legal_fidelity_synthetic.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out["by_condition"], indent=1))


def real() -> None:
    """real/manifest.jsonl is written by real_ocr.py: one row per photo with gt + OCR text."""
    rows = []
    for m in map(json.loads, (OCR / "real" / "outputs.jsonl").read_text(encoding="utf-8").splitlines()):
        rows.append({"id": m["id"], "condition": m["condition"], **score(m["gt"], m["ocr"])})
    out = {"by_condition": summarise(rows, lambda r: r["condition"]), "all": summarise(rows, lambda r: "all"),
           "pages": [{k: r[k] for k in ("id", "condition", "spurious_examples", "spurious_sections")} for r in rows
                     if r["spurious_numbers"] or r["spurious_sections"]]}
    (OCR / "legal_fidelity_real.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out["by_condition"], indent=1))


if __name__ == "__main__":
    real() if "--real" in sys.argv else synthetic()
