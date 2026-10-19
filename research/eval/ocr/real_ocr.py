"""
Real-world OCR evaluation (revision 2, comment M3): printed statute pages photographed with
mobile phones and scanned, instead of synthetically degraded renderings.

  python research/eval/ocr/real_ocr.py prepare   # writes real/print_pages.pdf + real/gt/*.txt
  (print the PDF, photograph / scan the pages, put the images in real/photos/, see real/README.md)
  venv\\Scripts\\python.exe research/eval/ocr/real_ocr.py run     # OCR every photo (GPU recommended)
  python research/eval/ocr/real_ocr.py score     # CER/WER + legal fidelity -> real_ocr_summary.json

Ground truth is the PDF text layer of each printed page, so nothing is typed by hand. Photos of
other real documents (notices, FIR copies) can be added as photos/D01_<condition>.jpg with a
hand-typed transcript gt/D01.txt.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
REAL = ROOT / "research" / "eval" / "ocr" / "real"
DATA = ROOT / "app" / "data"
ACTS = {  # two pages from each, chosen at random among pages with at least two section headings
    "BNS": "criminal_law/BNS.pdf",
    "BNSS": "criminal_law/THE BHARATIYA NAGARIK SURAKSHA SANHITA.pdf",
    "CPA": "special_laws/THE CONSUMER PROTECTION ACT.pdf",
    "ITA": "special_laws/THE INFORMATION TECHNOLOGY ACT.pdf",
    "POCSO": "special_laws/THE PROTECTION OF CHILDREN FROM SEXUAL OFFENCES ACT.pdf",
    "DVA": "special_laws/THE PROTECTION OF WOMEN FROM DOMESTIC VIOLENCE ACT.pdf",
    "POSH": "special_laws/THE SEXUAL HARASSMENT OF WOMEN AT WORKPLACE.pdf",
    "CONST": "citizen_rights/The Constituition Of India.pdf",
}
CONDITIONS = ["scan", "phone_flat", "phone_angle", "phone_lowlight", "phone_folded", "whatsapp"]
_HEAD = re.compile(r"^\s*(?:\d\[)?(\d{1,3}[A-Z]{0,2})\.\s*[\[(A-Z]", re.M)


def _pdf(rel: str) -> Path:
    p = DATA / rel
    if p.exists():
        return p
    hits = list(DATA.rglob(Path(rel).name))
    if not hits:
        raise FileNotFoundError(rel)
    return hits[0]


def prepare() -> None:
    import fitz

    (REAL / "gt").mkdir(parents=True, exist_ok=True)
    (REAL / "photos").mkdir(parents=True, exist_ok=True)
    rng = random.Random(11)
    out = fitz.open()
    index = []
    n = 0
    for act, rel in ACTS.items():
        doc = fitz.open(_pdf(rel))
        good = [i for i in range(3, doc.page_count) if len(_HEAD.findall(doc[i].get_text())) >= 2]
        for i in sorted(rng.sample(good, min(2, len(good)))):
            n += 1
            pid = f"P{n:02d}"
            (REAL / "gt" / f"{pid}.txt").write_text(doc[i].get_text(), encoding="utf-8")
            out.insert_pdf(doc, from_page=i, to_page=i)
            index.append({"page_id": pid, "act": act, "pdf_page": i + 1, "print_page": n})
    out.save(REAL / "print_pages.pdf")
    (REAL / "pages.json").write_text(json.dumps(index, indent=1))
    print(f"{n} pages -> {REAL / 'print_pages.pdf'}")


def run() -> None:
    from app.services.ocr_service import ocr_image

    outp = REAL / "outputs.jsonl"
    done = {json.loads(l)["id"] for l in outp.read_text(encoding="utf-8").splitlines()} if outp.exists() else set()
    photos = sorted(p for p in (REAL / "photos").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic", ".webp"))
    with outp.open("a", encoding="utf-8") as f:
        for p in photos:
            if p.stem in done:
                continue
            pid, cond = p.stem.split("_", 1)[0], p.stem.split("_", 1)[1] if "_" in p.stem else "unknown"
            cond = next((c for c in CONDITIONS if cond.startswith(c)), cond)
            gt = REAL / "gt" / f"{pid}.txt"
            if not gt.exists():
                print("no ground truth for", p.name, "- skipped")
                continue
            t0 = time.perf_counter()
            try:
                text, err = ocr_image(p), None
            except Exception as exc:
                text, err = "", repr(exc)[:300]
            f.write(json.dumps({"id": p.stem, "page_id": pid, "condition": cond, "gt": gt.read_text(encoding="utf-8"),
                                "ocr": text, "seconds": round(time.perf_counter() - t0, 1), "error": err},
                               ensure_ascii=False) + "\n")
            f.flush()
            print(p.name, cond, f"{time.perf_counter() - t0:.1f}s", err or "", flush=True)


def score() -> None:
    import jiwer
    from eval_ocr import norm, word_recall
    import legal_fidelity as lf

    rows = [json.loads(l) for l in (REAL / "outputs.jsonl").read_text(encoding="utf-8").splitlines()]
    g = defaultdict(list)
    for r in rows:
        ref, hyp = norm(r["gt"]), norm(r["ocr"])
        r.update(cer=jiwer.cer(ref, hyp) if hyp else 1.0, wer=jiwer.wer(ref, hyp) if hyp else 1.0,
                 word_recall=word_recall(ref, hyp))
        g[r["condition"]].append(r)
        g["all"].append(r)
    m = lambda xs: round(sum(xs) / len(xs), 4)
    out = {c: {"n": len(rs), "cer": m([r["cer"] for r in rs]), "wer": m([r["wer"] for r in rs]),
               "word_recall": m([r["word_recall"] for r in rs])} for c, rs in g.items()}
    (REAL.parent / "real_ocr_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    lf.real()


if __name__ == "__main__":
    {"prepare": prepare, "run": run, "score": score}[sys.argv[1]]()
