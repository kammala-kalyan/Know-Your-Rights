"""
Realistic simulated phone captures and scans of printed statute pages (revision 2, comment M3).

The first synthetic OCR set applied global skew, blur, noise and JPEG to a flat rendering. This
set models the physical capture process instead, page by page, from the PDF rendering (the text is
never redrawn, so the PDF text layer stays exact ground truth):

  paper     paper grain and low-frequency tint, warm colour cast
  geometry  page curl (smooth cylindrical displacement), page placed on a table background,
            perspective (keystone) projection from a hand-held camera, rotation
  folds     (phone_folded) a horizontal and a vertical crease: shading band + small offset
  light     uneven illumination, soft hand/phone shadow, low exposure (phone_lowlight)
  camera    12 MP sensor resampling, defocus, motion blur (low light), shot noise,
            phone JPEG quality 88; whatsapp: resized to 1600 px long side, JPEG quality 65
  scan      300 dpi flatbed: 0.6 deg skew, slight unevenness, mild noise, JPEG 90

These are simulations, not photographs of real paper; the paper must call them simulated.
Real photographs go to ocr/real/ (real_ocr.py) and are scored with the same metrics.

  python research/eval/ocr/realsim.py build
  venv\\Scripts\\python.exe research/eval/ocr/realsim.py run      # IndicOCR, GPU recommended
  python research/eval/ocr/realsim.py score
"""

from __future__ import annotations

import io
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
HERE = Path(__file__).resolve().parent
REAL = HERE / "real"
OUT = HERE / "realsim"
CONDITIONS = ["scan", "phone_flat", "phone_angle", "phone_lowlight", "phone_folded", "whatsapp"]
SEED = 2026


def render(act_pdf: Path, pno: int, dpi: int = 300) -> np.ndarray:
    import fitz
    pix = fitz.open(act_pdf)[pno].get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]
    return img.astype(np.float32) / 255.0


def lowfreq(shape, rng, scale=8, amp=1.0):
    h, w = shape
    small = rng.normal(0, 1, (max(2, h // (h // scale)), max(2, w // (w // scale))))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * amp


def paper(img, rng):
    h, w, _ = img.shape
    grain = rng.normal(0, 0.018, (h, w)).astype(np.float32)
    tint = lowfreq((h, w), rng, 6, 0.025).astype(np.float32)
    p = img * (1 + grain[..., None] + tint[..., None])
    return (p * np.array([1.0, 0.975, 0.93], np.float32)).astype(np.float32)  # warm off-white paper


def curl(img, rng, amp):
    h, w, _ = img.shape
    x = np.linspace(-1, 1, w)[None, :].repeat(h, 0)
    y = np.linspace(0, 1, h)[:, None].repeat(w, 1)
    phase = rng.uniform(0, np.pi)
    dy = amp * h * 0.01 * (np.sin(np.pi * y + phase) * (x ** 2))
    dx = amp * w * 0.006 * np.sin(np.pi * x) * (y - 0.5)
    mapx = (np.arange(w)[None, :] + dx).astype(np.float32)
    mapy = (np.arange(h)[:, None] + dy).astype(np.float32)
    shade = 1 - 0.06 * amp * x ** 2
    return cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * shade[..., None].astype(np.float32)


def folds(img, rng):
    h, w, _ = img.shape
    out = img.copy()
    for axis, pos in ((0, h * rng.uniform(0.47, 0.53)), (1, w * rng.uniform(0.47, 0.53))):
        coord = np.arange(h if axis == 0 else w) - pos
        band = 1 - 0.16 * np.exp(-(coord / 6.0) ** 2) + 0.05 * np.exp(-((coord - 14) / 18.0) ** 2)
        band = band.astype(np.float32)
        out *= band[:, None, None] if axis == 0 else band[None, :, None]
        shift = int(rng.integers(1, 4))  # paper does not lie flat across the crease
        if axis == 0:
            k = int(pos)
            out[k:] = np.roll(out[k:], shift, axis=1)
        else:
            k = int(pos)
            out[:, k:] = np.roll(out[:, k:], shift, axis=0)
    return out


def table(h, w, rng):
    base = np.array([0.42, 0.30, 0.20]) * rng.uniform(0.8, 1.2)  # wooden desk
    streaks = cv2.resize(rng.normal(0, 1, (h // 40, 4)), (w, h), interpolation=cv2.INTER_CUBIC)
    t = base[None, None, :] * (1 + 0.12 * streaks[..., None] + rng.normal(0, 0.03, (h, w, 1)))
    return t.astype(np.float32)


def project(page, rng, tilt, rot_deg, canvas_scale=1.18):
    ph, pw, _ = page.shape
    H, W = int(ph * canvas_scale), int(pw * canvas_scale)
    bg = table(H, W, rng)
    ox, oy = (W - pw) / 2, (H - ph) / 2
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    c = np.float32([[ox, oy], [ox + pw, oy], [ox + pw, oy + ph], [ox, oy + ph]])
    # keystone: the top edge further away (hand-held phone tilted towards the user)
    k = tilt * pw
    c += np.float32([[k, k * 0.3], [-k, k * 0.3], [k * 0.2, 0], [-k * 0.2, 0]])
    c += rng.normal(0, 0.006 * pw, c.shape).astype(np.float32)
    ang = np.deg2rad(rot_deg)
    centre = c.mean(0)
    R = np.float32([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    c = (c - centre) @ R.T + centre
    M = cv2.getPerspectiveTransform(src, c.astype(np.float32))
    warped = cv2.warpPerspective(page, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.ones((ph, pw), np.float32), M, (W, H))
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    shadow = cv2.GaussianBlur(np.roll(mask, (12, 9), (0, 1)), (61, 61), 0)  # page casts a faint shadow
    bg = bg * (1 - 0.35 * shadow[..., None])
    mask = mask[..., None]
    return warped * mask + bg * (1 - mask)


def lighting(img, rng, exposure=1.0, hand_shadow=True):
    h, w, _ = img.shape
    gx, gy = rng.uniform(-1, 1, 2)
    xx, yy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    light = 1 - 0.18 * (gx * xx + gy * yy + 1) / 2 - 0.10 * (xx ** 2 + yy ** 2) / 2
    if hand_shadow:  # soft shadow of the phone / hand from one side
        cx, cy = rng.uniform(-0.2, 0.9), rng.uniform(0.4, 1.3)
        d = np.sqrt(((xx - cx) / 0.7) ** 2 + ((yy - cy) / 0.45) ** 2)
        light *= 1 - 0.28 * np.clip(1.2 - d, 0, 1)
    return img * (light * exposure).astype(np.float32)[..., None]


def camera(img, rng, defocus, motion=0, noise=0.012, long_side=4000):
    h, w, _ = img.shape
    s = long_side / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    if defocus > 0:
        img = cv2.GaussianBlur(img, (0, 0), defocus)
    if motion > 0:
        k = np.zeros((motion, motion), np.float32)
        k[motion // 2, :] = 1 / motion
        M = cv2.getRotationMatrix2D((motion / 2, motion / 2), rng.uniform(0, 180), 1)
        k = cv2.warpAffine(k, M, (motion, motion))
        img = cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))
    shot = rng.normal(0, 1, img.shape).astype(np.float32) * np.sqrt(np.clip(img, 0, 1)) * noise
    chroma = cv2.resize(rng.normal(0, noise * 0.6, (img.shape[0] // 4, img.shape[1] // 4, 3)).astype(np.float32),
                        (img.shape[1], img.shape[0]))
    return np.clip(img + shot + chroma, 0, 1)


def jpeg(img, q, long_side=None):
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)[..., ::-1]
    if long_side:
        h, w = u8.shape[:2]
        s = long_side / max(h, w)
        u8 = cv2.resize(u8, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes()


def capture(page, cond, rng) -> bytes:
    if cond == "scan":
        p = paper(page, rng)
        h, w, _ = p.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-0.6, 0.6), 1)
        p = cv2.warpAffine(p, M, (w, h), borderValue=(1, 1, 1))
        p = lighting(p, rng, 1.02, hand_shadow=False)
        p = camera(p, rng, defocus=0.5, noise=0.006, long_side=max(h, w))
        return jpeg(p, 90)
    p = paper(page, rng)
    if cond == "phone_folded":
        p = folds(p, rng)
    p = curl(p, rng, {"phone_flat": 0.6, "phone_angle": 1.0, "phone_lowlight": 0.8,
                      "phone_folded": 1.6, "whatsapp": 0.6}[cond])
    tilt, rot = {"phone_flat": (0.015, rng.uniform(-2, 2)), "phone_angle": (rng.uniform(0.07, 0.11), rng.uniform(-7, 7)),
                 "phone_lowlight": (0.03, rng.uniform(-3, 3)), "phone_folded": (0.03, rng.uniform(-3, 3)),
                 "whatsapp": (0.015, rng.uniform(-2, 2))}[cond]
    p = project(p, rng, tilt, rot)
    p = lighting(p, rng, exposure=0.55 if cond == "phone_lowlight" else 1.0)
    if cond == "phone_lowlight":
        p = np.clip(p, 0, 1) ** 1.15
        p = camera(p, rng, defocus=1.1, motion=7, noise=0.035)
    else:
        p = camera(p, rng, defocus={"phone_angle": 1.0}.get(cond, 0.8), noise=0.014)
    if cond == "whatsapp":
        return jpeg(p, 65, long_side=1600)
    return jpeg(p, 88)


def build() -> None:
    from real_ocr import ACTS, _pdf

    OUT.mkdir(exist_ok=True)
    pages = json.loads((REAL / "pages.json").read_text())
    man = []
    for i, pg in enumerate(pages):
        base = render(_pdf(ACTS[pg["act"]]), pg["pdf_page"] - 1)
        for j, cond in enumerate(CONDITIONS):
            rng = np.random.default_rng(SEED + 100 * i + j)
            name = f"{pg['page_id']}_{cond}"
            (OUT / f"{name}.jpg").write_bytes(capture(base, cond, rng))
            man.append({"id": name, "page_id": pg["page_id"], "act": pg["act"], "condition": cond,
                        "image": f"{name}.jpg", "gt": (REAL / "gt" / f"{pg['page_id']}.txt").read_text(encoding="utf-8")})
        print("built", pg["page_id"], flush=True)
    (OUT / "manifest.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in man), encoding="utf-8")
    print(len(man), "images ->", OUT)


OCR_LONG_SIDE = 2339  # A4 at 200 dpi, the resolution the app renders PDFs at for OCR


def _ocr_input(path: Path) -> Path:
    """12 MP captures took about 4 min each on the 4 GB GPU (3.9 GB in use), so images are
    downscaled to OCR_LONG_SIDE before OCR, as an upload pipeline would. Smaller images
    (WhatsApp, 1600 px) are passed unchanged."""
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    if max(h, w) <= OCR_LONG_SIDE:
        return path
    s = OCR_LONG_SIDE / max(h, w)
    small = OUT / "_ocr_input" / path.name
    small.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(small), cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    return small


def run() -> None:
    from app.services.ocr_service import ocr_image

    man = [json.loads(l) for l in (OUT / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    outp = OUT / "outputs.jsonl"
    done = {json.loads(l)["id"] for l in outp.read_text(encoding="utf-8").splitlines()} if outp.exists() else set()
    with outp.open("a", encoding="utf-8") as f:
        for k, m in enumerate(man, 1):
            if m["id"] in done:
                continue
            t0 = time.perf_counter()
            try:
                text, err = ocr_image(_ocr_input(OUT / m["image"])), None
            except Exception as exc:
                text, err = "", repr(exc)[:300]
            f.write(json.dumps({**{x: m[x] for x in ("id", "page_id", "act", "condition", "gt")}, "ocr": text,
                                "seconds": round(time.perf_counter() - t0, 1), "error": err}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{k}/{len(man)}] {m['id']} {time.perf_counter() - t0:.1f}s {err or ''}", flush=True)


def score() -> None:
    import jiwer
    from eval_ocr import norm, word_recall
    import legal_fidelity as lf

    rows = [json.loads(l) for l in (OUT / "outputs.jsonl").read_text(encoding="utf-8").splitlines()]
    g = defaultdict(list)
    for r in rows:
        ref, hyp = norm(r["gt"]), norm(r["ocr"])
        r.update(cer=jiwer.cer(ref, hyp) if hyp else 1.0, wer=jiwer.wer(ref, hyp) if hyp else 1.0,
                 word_recall=word_recall(ref, hyp), **lf.score(r["gt"], r["ocr"]))
        g[r["condition"]].append(r)
    m = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    out = {}
    for c in CONDITIONS:
        rs = g.get(c, [])
        if not rs:
            continue
        out[c] = {"n": len(rs), "cer": m([r["cer"] for r in rs]), "wer": m([r["wer"] for r in rs]),
                  "word_recall": m([r["word_recall"] for r in rs]),
                  "number_recall": m([r["number_recall"] for r in rs]),
                  "pages_with_spurious_number": sum(r["spurious_numbers"] > 0 for r in rs),
                  "spurious_numbers_per_page": m([r["spurious_numbers"] for r in rs]),
                  "term_recall": m([r["term_recall"] for r in rs]),
                  "section_recall": m([r["section_recall"] for r in rs if r["section_recall"] is not None]),
                  "section_precision": m([r["section_precision"] for r in rs if r["section_precision"] is not None]),
                  "pages_with_wrong_section_label": sum(bool(r["spurious_sections"]) for r in rs),
                  "errors": sum(bool(r["error"]) for r in rs)}
    examples = [{"id": r["id"], "spurious_numbers": r["spurious_examples"], "wrong_sections": r["spurious_sections"]}
                for r in rows if r["spurious_sections"]]
    (HERE / "realsim_summary.json").write_text(json.dumps({"by_condition": out, "wrong_section_examples": examples},
                                                          indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"build": build, "run": run, "score": score}[sys.argv[1]]()
