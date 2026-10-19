"""
Native-speaker validation of the translated test questions (revision 2, comment M2).

  python research/eval/native_review.py make    # writes one review sheet per language
  python research/eval/native_review.py apply   # reads the filled sheets, writes the validated set

Workflow
 1. `make` writes research/eval/native_review/<lang>_review.csv (UTF-8, opens in Excel or
    Google Sheets). Each row shows the English question and the machine translation.
 2. One native speaker per language fills RATING (natural / understandable / wrong) and, for
    any row not rated natural, CORRECTED with how a person would actually ask the question.
    Reviewer name and background go in the first data row's REVIEWER column.
 3. `apply` writes dataset/questions_multilingual_native.jsonl (corrected where given, else the
    original) and results/native_review_summary.json (ratings per language), then
      python research/eval/run_retrieval.py --configs A0_original D3_full --langs hi-nat te-nat ...
      python research/eval/run_pivot.py --native
    gives retrieval on the validated questions next to the machine-translated ones.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research" / "eval" / "dataset"
DIR = ROOT / "research" / "eval" / "native_review"
RES = ROOT / "research" / "eval" / "results"
NAMES = {"hi": "Hindi", "te": "Telugu", "ta": "Tamil", "kn": "Kannada", "bn": "Bengali", "mr": "Marathi"}
COLS = ["ID", "ENGLISH QUESTION", "MACHINE TRANSLATION",
        "RATING (natural / understandable / wrong)", "CORRECTED (how a person would ask it)", "COMMENT", "REVIEWER"]


def rows() -> list[dict]:
    return [json.loads(l) for l in (DATA / "questions_multilingual.jsonl").read_text(encoding="utf-8").splitlines()]


def make() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    for lang, name in NAMES.items():
        with (DIR / f"{lang}_review.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            for i, r in enumerate(rows()):
                w.writerow([r["id"], r["question_en"], r["translations"][lang], "", "", "",
                            "name, native language, city" if i == 0 else ""])
    print(f"wrote {len(NAMES)} sheets to {DIR}")


def apply() -> None:
    data = rows()
    summary = {}
    for lang in NAMES:
        p = DIR / f"{lang}_review.csv"
        if not p.exists():
            continue
        with p.open(encoding="utf-8-sig") as f:
            filled = {r["ID"]: r for r in csv.DictReader(f)}
        ratings = Counter()
        corrected = 0
        for r in data:
            f_row = filled.get(r["id"], {})
            rating = (f_row.get(COLS[3]) or "").strip().lower()
            ratings[rating or "unrated"] += 1
            fix = (f_row.get(COLS[4]) or "").strip()
            r.setdefault("translations_native", dict(r["translations"]))
            if fix and fix != r["translations"][lang]:
                r["translations_native"][lang] = fix
                corrected += 1
        reviewer = next(iter(filled.values()), {}).get("REVIEWER", "")
        summary[lang] = {"ratings": dict(ratings), "corrected": corrected, "n": len(data), "reviewer": reviewer}
        print(lang, summary[lang])
    for r in data:
        r.setdefault("translations_native", dict(r["translations"]))
    (DATA / "questions_multilingual_native.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")
    (RES / "native_review_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"make": make, "apply": apply}[sys.argv[1] if len(sys.argv) > 1 else "make"]()
