"""
Freeze the text of every gold section into research/eval/dataset/gold_section_texts.json.

The text comes from the same statute parser the system uses (app/services/statute_chunker),
so gold coverage is scored against the corpus exactly as ingested.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.services.document_loader import act_code, read_file_text  # noqa: E402
from app.services.statute_chunker import _find_sections  # noqa: E402

OUT = ROOT / "research" / "eval" / "dataset" / "gold_section_texts.json"


def main() -> None:
    needed: set[tuple[str, str]] = set()
    for name in ("questions_en.jsonl", "questions_ext.jsonl"):
        f = ROOT / "research/eval/dataset" / name
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            for g in json.loads(line)["gold"]:
                needed.add((g["act"], g["section"]))

    texts: dict[str, str] = {}
    for pdf in sorted((ROOT / "app/data").rglob("*.pdf")):
        code = act_code(pdf.name)
        if not code:
            continue
        sections = _find_sections(read_file_text(pdf).replace("\r", "\n").split("\n"))
        for (a, s) in needed:
            if a == code and s in sections:
                texts[f"{a}:{s}"] = sections[s]

    missing = sorted(f"{a}:{s}" for a, s in needed if f"{a}:{s}" not in texts)
    OUT.write_text(json.dumps(texts, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(texts)} gold sections written; missing: {missing}")


if __name__ == "__main__":
    main()
