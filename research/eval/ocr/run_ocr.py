"""
Run the system's OCR (app/services/ocr_service.py -> IndicOCR) over the OCR set.
Must run with the project venv (IndicOCR needs transformers >= 5.7):

  venv\\Scripts\\python.exe research/eval/ocr/run_ocr.py [--part A|B] [--limit N]

Results are appended to research/eval/ocr/ocr_outputs.jsonl; finished images are skipped on rerun.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from app.services.ocr_service import ocr_image  # noqa: E402

SET = ROOT / "research" / "eval" / "ocr" / "set"
OUT = ROOT / "research" / "eval" / "ocr" / "ocr_outputs.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B"], default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    items = [json.loads(l) for l in (SET / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.part:
        items = [m for m in items if m["part"] == args.part]
    done = set()
    if OUT.exists():
        done = {json.loads(l)["id"] for l in OUT.read_text(encoding="utf-8").splitlines()}
    todo = [m for m in items if m["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]

    with OUT.open("a", encoding="utf-8") as f:
        for i, m in enumerate(todo, 1):
            t0 = time.perf_counter()
            try:
                text, err = ocr_image(SET / m["image"]), None
            except Exception as exc:  # keep going; record the failure
                text, err = "", repr(exc)[:300]
            sec = time.perf_counter() - t0
            f.write(json.dumps({"id": m["id"], "ocr": text, "seconds": round(sec, 2), "error": err},
                               ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {m['id']} {sec:.1f}s {'ERR ' + err if err else ''}", flush=True)


if __name__ == "__main__":
    main()
