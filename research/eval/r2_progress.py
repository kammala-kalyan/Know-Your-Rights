"""
Live progress board for the second paper revision (reviewer comments M1-M6, m1-m4).

  python research/eval/r2_progress.py          # refreshes every 3 s, Ctrl+C to quit
  python research/eval/r2_progress.py --once   # one snapshot

Steps are detected from the files the work produces where possible; the rest are
marked done in research/eval/status_r2.json. Weights are estimated hours.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "research" / "eval"
RET = EV / "results" / "retrieval"
STATUS = EV / "status_r2.json"
WIDTH = 30
LANGS = ["en", "hi", "te", "ta", "kn", "bn", "mr"]
L_CONFIGS = ["L1_no_sections", "D2_m_dense_mrerank", "L3_no_m_embed", "L4_no_rerank", "L5_en_rerank"]


def status() -> dict:
    try:
        return json.loads(STATUS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def flag(key: str):
    return lambda st: 1.0 if st.get(key) else 0.0


def files_frac(paths):
    return lambda st: sum(p.exists() for p in paths) / len(paths)


def lines_frac(path: Path, total: int):
    def f(st):
        try:
            return min(1.0, len(path.read_text(encoding="utf-8").splitlines()) / total)
        except OSError:
            return 0.0
    return f


ABL_RUNS = [RET / f"{c}__{l}.jsonl" for c in L_CONFIGS for l in LANGS]

# task -> (title, hours, [(step, weight, progress_fn)])
TASKS = [
    ("M5", "Ablation / component contributions", 10, [
        ("window + m-E5 index", 1, files_frac([EV / "indexes" / "window_e5" / "build_info.json"])),
        ("leave-one-out runs (5 configs x 7 langs)", 5, files_frac(ABL_RUNS)),
        ("significance tests", 1, flag("m5_sig")),
        ("paper table + text", 3, flag("m5_paper")),
    ]),
    ("M6", "Abstention calibration", 10, [
        ("analysis script (5 strategies, CV)", 4, files_frac([EV / "results" / f"abstention_analysis_{c}.json"
                                                             for c in ("D3_full", "B2_statute_hybrid", "A0_original")])),
        ("trade-off figure", 2, flag("m6_fig")),
        ("paper table + text", 4, flag("m6_paper")),
    ]),
    ("M1", "Larger test set + public benchmark", 24, [
        ("benchmark data obtained", 4, flag("m1_data")),
        ("AILA benchmark: 12 configs", 8, lambda st: sum(1 for k in __import__("json").loads((EV / "results" / "aila_summary.json").read_text()) if not k.startswith("_")) / 12 if (EV / "results" / "aila_summary.json").exists() else 0),
        ("extended author test set", 8, flag("m1_ext")),
        ("paper text", 4, flag("m1_paper")),
    ]),
    ("M4", "Claim-level citation support", 18, [
        ("generation on 85 test questions", 6, lines_frac(EV / "results" / "generation_r2_D3_full.jsonl", 85)),
        ("claim-level NLI / LLM-judge check", 6, flag("m4_judge")),
        ("human audit sheet", 1, flag("m4_sheet")),
        ("expert (law student) audit of 52 statements", 3, files_frac([EV / "results" / "claims_expert_summary.json"])),
        ("paper text", 2, flag("m4_paper")),
    ]),
    ("M3", "Real-world OCR (needs your photos)", 14, [
        ("photo guide + scoring script", 4, flag("m3_kit")),
        ("legal-fidelity metrics (synthetic set)", 2, files_frac([EV / "ocr" / "legal_fidelity_synthetic.json"])),
        ("realistic simulated captures: OCR 48 images", 4, lines_frac(EV / "ocr" / "realsim" / "outputs.jsonl", 48)),
        ("real scans/photos collected (YOU)", 5, flag("m3_photos")),
        ("evaluated + paper text", 5, flag("m3_paper")),
    ]),
    ("M2", "Native speakers + translated answers", 10, [
        ("question review sheets (6 languages)", 2, flag("m2_kit")),
        ("questions reviewed by native speakers", 2, flag("m2_review")),
        ("translate 15 answers x 6 languages (90)", 3, lines_frac(EV / "results" / "answers_translated.jsonl", 90)),
        ("automatic answer checks + answer sheets", 1, files_frac([EV / "results" / "answer_translation_summary.json"])),
        ("paper + letter text", 2, flag("m2_answers_paper")),
    ]),
    ("m1-4", "Minor comments", 16, [
        ("m1 related-work distinction", 4, flag("m1r")),
        ("m2 parameter details table", 3, flag("m2r")),
        ("m3 figures/tables formatting", 6, flag("m3r")),
        ("m4 conclusion + outdated law", 3, flag("m4r")),
    ]),
    ("R", "Response letter + final PDF (10 pages)", 4, [
        ("response letter", 2, flag("letter")),
        ("PDF compiles cleanly", 1, flag("pdf")),
        ("trim back to 10 pages", 1, flag("ten_pages")),
    ]),
]


def bar(frac: float, width: int = WIDTH) -> str:
    n = round(frac * width)
    return "█" * n + "░" * (width - n)


RES = EV / "results"
# background jobs in the order they run: (name, file, how to count, total)
JOBS = [
    ("M4  Mistral answers", RES / "generation_r2_D3_full.jsonl", "lines", 85),
    ("M1  AILA benchmark (12 configs)", RES / "r2_aila.log", "R@5", 12),
    ("M5  A0 reproduction check", RES / "r2_repro_A0.log", "R@5", 1),
    ("M1  extended set (12 configs)", RES / "r2_ext_fix.log", "R@5", 12),
    ("M5  L3 rerun (7 languages)", RES / "r2_L3_fix.log", "R@5", 7),
    ("M1  AILA official setting (MAP)", RES / "r2_aila_official.log", "CHAIN4_DONE", 1),
    ("M3  build simulated photos (16 pages)", RES / "r2_realsim_build.log", "built", 16),
    ("M3  OCR on simulated photos (P01-P08: 48)", EV / "ocr" / "realsim" / "outputs.jsonl", "lines", 48),
    ("M4  claim check: NLI", RES / "r2_claims_nli.log", "NLI done", 1),
    ("M4  claim check: Mistral judge", RES / "r2_claims_judge.log", "judged", 0),
    ("M4  claim report", RES / "r2_claims_report.log", "CHAIN2_DONE", 1),
    ("M2  translate answers into 6 languages (90)", RES / "answers_translated.jsonl", "lines", 90),
    ("M2  score translations + answer sheets", RES / "answer_translation_summary.json", "overall", 1),
]


def _count(path: Path, how: str) -> tuple[int, float]:
    """Returns (items done, seconds since the file last changed)."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        age = time.time() - path.stat().st_mtime
    except OSError:
        return -1, 1e9
    if how == "lines":
        return len(text.splitlines()), age
    if how == "judged":  # "judged 41/230" -> fraction stored as per-mille
        import re
        if (RES / "claims_summary_D3_full.json").exists():  # the report runs only after the judge finished
            return 1000, age
        m = re.findall(r"judged (\d+)/(\d+)", text)
        return (int(1000 * int(m[-1][0]) / int(m[-1][1])) if m else 0), age
    return text.count(how), age


def live_jobs() -> list[str]:
    out = ["  LIVE JOBS (background, run one after another)"]
    for name, path, how, total in JOBS:
        n, age = _count(path, how)
        tot = 1000 if how == "judged" else total
        if n < 0:
            sym, frac, note = "·", 0.0, "waiting"
        else:
            frac = min(1.0, n / tot) if tot else 0.0
            if frac >= 1:
                sym, note = "✔", "done"
            elif age < 600 and path.stat().st_size > 0:
                sym, note = "▶", "running"
            else:
                sym, note = "·", "waiting" if n == 0 else "paused/stopped?"
        count = f"{frac * 100:.0f}%" if how == "judged" else f"{max(n, 0)}/{total}"
        out.append(f"  {sym} {name:38s} [{bar(frac, 16)}] {count:>7s}  {note}")
    return out


def render() -> str:
    st = status()
    lines = ["", "  PAPER REVISION 2 — PROGRESS", "  " + "=" * 74]
    done_h = total_h = 0.0
    for code, title, hours, steps in TASKS:
        w = sum(s[1] for s in steps)
        frac = sum(s[1] * s[2](st) for s in steps) / w
        done_h += frac * hours
        total_h += hours
        mark = "✔" if frac >= 1 else ("▶" if frac > 0 else " ")
        lines.append(f" {mark} {code:5s} {title:42s} [{bar(frac, 20)}] {frac * 100:5.1f}%")
        for name, _, fn in steps:
            p = fn(st)
            sym = "✔" if p >= 1 else ("…" if p > 0 else "·")
            extra = f" {p * 100:.0f}%" if 0 < p < 1 else ""
            lines.append(f"          {sym} {name}{extra}")
    overall = done_h / total_h
    lines += ["  " + "-" * 74,
              f"  OVERALL  [{bar(overall)}] {overall * 100:5.1f}% done | {100 - overall * 100:5.1f}% left",
              f"  (~{done_h:.0f} of {total_h:.0f} work-hours)",
              ""] + live_jobs() + ["",
              f"  NOW RUNNING : {st.get('now', '-')}",
              f"  NEXT        : {st.get('next', '-')}",
              f"  WAITING ON YOU: {st.get('blocked', '-')}",
              f"  updated {time.strftime('%H:%M:%S')}   (Ctrl+C to quit)"]
    return "\n".join(lines)


def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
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
