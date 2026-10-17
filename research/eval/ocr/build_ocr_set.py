"""
Build the OCR evaluation set (synthetic, with exact ground truth).

Part A - printed statute pages: pages of the corpus PDFs rendered at 200 dpi. Ground truth
         is the PDF's own text layer, so nothing is typed by hand.
Part B - Indian-language text: the translated test questions rendered as printed text with
         the Nirmala UI font (covers Devanagari, Bengali, Telugu, Tamil, Kannada scripts).

Each image is produced in up to three conditions:
  clean - the rendering itself
  scan  - grey, 1 deg skew, slight blur, sensor noise, JPEG quality 60
  photo - half resolution, 2.5 deg skew, uneven lighting, blur, JPEG quality 40

These are rendered and synthetically degraded images, NOT real scans or photographs; the
paper must say so. Real photos can be added under research/eval/ocr/real/ as <name>.jpg + <name>.txt.

  python research/eval/ocr/build_ocr_set.py
"""

from __future__ import annotations

import io
import json
import random
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "eval" / "ocr" / "set"
FONT = "C:/Windows/Fonts/Nirmala.ttc"
SEED = 7

PAGES_PER_ACT = 2
ACTS = {
    "BNS": "criminal_law/BNS.pdf",
    "BNSS": "criminal_law/THE BHARATIYA NAGARIK SURAKSHA SANHITA.pdf",
    "CPA": "special_laws/THE CONSUMER PROTECTION ACT.pdf",
    "ITA": "special_laws/THE INFORMATION TECHNOLOGY ACT.pdf",
    "MVA": "special_laws/THE MOTOR VEHICLES ACT.pdf",
    "POCSO": "special_laws/THE PROTECTION OF CHILDREN FROM SEXUAL OFFENCES ACT.pdf",
}


def degrade(img: Image.Image, mode: str, rng: random.Random) -> Image.Image:
    img = img.convert("L")
    if mode == "clean":
        return img
    if mode == "photo":
        w, h = img.size
        img = img.resize((w // 2, h // 2), Image.BILINEAR)
    angle = 1.0 if mode == "scan" else 2.5
    img = img.rotate(angle * (1 if rng.random() < 0.5 else -1), expand=True, fillcolor=255,
                     resample=Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(0.8 if mode == "scan" else 1.1))
    a = np.asarray(img).astype(np.float32)
    if mode == "photo":
        h, w = a.shape
        grad = np.linspace(0.75, 1.0, w)[None, :] * np.linspace(0.85, 1.0, h)[:, None]
        a = a * grad + 20 * (1 - grad)
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    a = a + nrng.normal(0, 10 if mode == "scan" else 14, a.shape)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=60 if mode == "scan" else 40)
    return Image.open(io.BytesIO(buf.getvalue())).convert("L")


def render_text(text: str) -> Image.Image:
    """Render with PyMuPDF's HTML engine, which shapes Indic scripts with HarfBuzz.
    (Pillow here has no raqm support and mis-orders vowel signs and conjuncts.)"""
    doc = fitz.open()
    page = doc.new_page(width=520, height=260)
    css = "@font-face {font-family: nirm; src: url(Nirmala.ttc);} p {font-family: nirm; font-size: 15px;}"
    rect = fitz.Rect(24, 24, 496, 250)
    _, scale = page.insert_htmlbox(rect, f"<p>{text}</p>", css=css, archive=fitz.Archive(str(Path(FONT).parent)))
    assert scale == 1, "text did not fit at full size"
    # crop the page to the text height
    bottom = max(b[3] for b in page.get_text("blocks")) + 24
    pix = page.get_pixmap(dpi=200, clip=fitz.Rect(0, 0, 520, bottom))
    return Image.open(io.BytesIO(pix.tobytes("png")))


def main() -> None:
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []

    # Part A: statute pages
    for code, rel in ACTS.items():
        doc = fitz.open(str(ROOT / "app" / "data" / rel))
        n = len(doc)
        # deterministic pages in the body of the Act, avoiding the contents pages
        picks = [int(n * f) for f in (0.45, 0.75)][:PAGES_PER_ACT]
        for pno in picks:
            page = doc[pno]
            gt = page.get_text()
            if len(gt.split()) < 80:
                continue
            base = Image.open(io.BytesIO(page.get_pixmap(dpi=200).tobytes("png")))
            for mode in ("clean", "scan", "photo"):
                name = f"A_{code}_p{pno + 1}_{mode}"
                degrade(base, mode, rng).save(OUT / f"{name}.png")
                manifest.append({"id": name, "part": "A", "lang": "en", "act": code, "page": pno + 1,
                                 "mode": mode, "image": f"{name}.png", "gt": gt})

    # Part B: translated questions rendered as printed text
    ml = [json.loads(l) for l in (ROOT / "research/eval/dataset/questions_multilingual.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in ml:
        if not r["answerable"]:
            continue
        texts = {"en": r["question_en"], **r["translations"]}
        for lang, text in texts.items():
            base = render_text(text)
            for mode in ("clean", "photo"):
                name = f"B_{r['id']}_{lang}_{mode}"
                degrade(base, mode, rng).save(OUT / f"{name}.png")
                manifest.append({"id": name, "part": "B", "lang": lang, "qid": r["id"], "mode": mode,
                                 "image": f"{name}.png", "gt": text})

    (OUT / "manifest.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest),
                                        encoding="utf-8")
    from collections import Counter
    print(len(manifest), "images", Counter((m["part"], m["mode"]) for m in manifest))


if __name__ == "__main__":
    main()
