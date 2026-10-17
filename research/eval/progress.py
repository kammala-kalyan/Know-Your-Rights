"""
Live progress board for the remaining work.

  python research/eval/progress.py          # refreshes every 3 s, Ctrl+C to quit
  python research/eval/progress.py --once   # one snapshot

Progress is read from files the work produces: OCR outputs, result files, and
research/eval/status.json (steps marked done as they are completed). Weights are estimated minutes.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "research" / "eval" / "status.json"
WIDTH = 30


def status() -> dict:
    try:
        return json.loads(STATUS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def ocr_ids() -> list[str]:
    p = ROOT / "research" / "eval" / "ocr" / "ocr_outputs.jsonl"
    try:
        return [json.loads(l)["id"] for l in p.open(encoding="utf-8")]
    except OSError:
        return []


def stages() -> list[tuple[str, float, float, float]]:
    """(name, done, total, weight_minutes)"""
    st, ids = status(), ocr_ids()
    flag = lambda k: 1 if st.get(k) else 0  # noqa: E731
    return [
        ("Experiments + paper draft (earlier)", 1, 1, 120),
        ("Free disk/memory, fix translation", flag("fix_translation"), 1, 5),
        ("Verify app (Hindi, English, abstain)", flag("verify_app"), 1, 10),
        ("Parse 9 new Acts (codes, Contract Act fix)", flag("parse_new_acts"), 1, 10),
        ("Build app index with new Acts", 1 if (ROOT / "app/data/faiss_db_app_v2/build_info.json").exists() else 0, 1, 25),
        ("Switch app + test rent/salary questions", flag("switch_app"), 1, 10),
        ("OCR: statute pages", sum(i.startswith("A_") for i in ids), 36, 25),
        ("OCR: 7-language text images", sum(i.startswith("B_") for i in ids), 336, 25),
        ("OCR scoring + retrieval impact", 1 if (ROOT / "research/eval/ocr/ocr_summary.json").exists() else 0, 1, 5),
        ("English pivot: code (retrieval, gate, LLM)", flag("pivot_code"), 1, 10),
        ("English pivot: HF access + evaluation", 1 if (ROOT / "research/eval/results/pivot_summary.json").exists() else 0, 1, 15),
        ("Paper: OCR results + translation", flag("paper_updated"), 1, 15),
        ("Final compile + review", flag("final_review"), 1, 5),
    ]


def bar(frac: float, width: int = WIDTH) -> str:
    full = int(round(frac * width))
    return "█" * full + "░" * (width - full)


def render() -> str:
    st = stages()
    total = sum(w for *_, w in st)
    done = sum(w * min(1.0, d / t) for _, d, t, w in st)
    remaining_work = sum(w * (1 - min(1.0, d / t)) for _, d, t, w in st)
    lines = ["", "  Project progress", "  " + "─" * 66]
    for name, d, t, w in st:
        f = min(1.0, d / t)
        mark = "done" if f >= 1 else ("running" if f > 0 else "waiting")
        count = f"({int(d)}/{int(t)})" if t > 1 else ""
        lines.append(f"  {name:38s} {bar(f, 14)} {f*100:5.1f}% {mark:7s} {count}")
    lines.append("  " + "─" * 66)
    lines.append(f"  OVERALL  {bar(done / total)}  {done / total * 100:5.1f}% done, "
                 f"{remaining_work / total * 100:4.1f}% left")
    lines.append(f"  Estimated time left: ~{remaining_work:.0f} min")
    lines.append(f"  Updated {time.strftime('%H:%M:%S')}   (Ctrl+C to quit)")
    return "\n".join(lines)


def main() -> None:
    if "--once" in sys.argv:
        print(render())
        return
    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            print(render(), flush=True)
            time.sleep(3)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
