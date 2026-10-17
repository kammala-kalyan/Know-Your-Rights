"""
Score the OCR outputs and measure how OCR errors affect retrieval.

  python research/eval/ocr/eval_ocr.py          (system Python: needs jiwer + the retrieval stack)

Outputs research/eval/ocr/ocr_summary.json with
  - CER / WER / word recall per part x language x condition
  - Part B: Recall@5 of the full system (D3) with OCR text as the query, compared with the
    typed query on the same questions
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "eval"))

SET = ROOT / "research" / "eval" / "ocr" / "set"
OUTS = ROOT / "research" / "eval" / "ocr" / "ocr_outputs.jsonl"
_MD = re.compile(r"[#*_`>|]+")


def norm(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = t.replace("‐", "-").replace("‑", "-")
    t = _MD.sub(" ", t)
    return " ".join(t.split())


def word_recall(ref: str, hyp: str) -> float:
    r, h = Counter(ref.lower().split()), Counter(hyp.lower().split())
    return sum((r & h).values()) / max(1, sum(r.values()))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


async def retrieval_impact(rows: list[dict]) -> dict:
    from configs import CONFIGS
    from metrics import gold_signature, per_question_metrics
    from app.services.rag_chain import retrieve

    cfg = CONFIGS["D3_full"]["cfg"]
    gold_texts = json.loads((ROOT / "research/eval/dataset/gold_section_texts.json").read_text(encoding="utf-8"))
    qs = {json.loads(l)["id"]: json.loads(l) for l in
          (ROOT / "research/eval/dataset/questions_multilingual.jsonl").read_text(encoding="utf-8").splitlines()}
    res = defaultdict(list)
    for r in rows:
        q = qs[r["qid"]]
        sigs = [gold_signature(gold_texts[f"{g['act']}:{g['section']}"]) for g in q["gold"]]
        hits = await retrieve(r["ocr_norm"] or " ", cfg, {})
        m_ocr = per_question_metrics([h["text"] for h in hits], sigs)
        res[(r["lang"], r["mode"])].append((r["qid"], m_ocr["recall@5"]))
    # typed-query baseline on the same questions, from the stored D3 runs
    out = {}
    for (lang, mode), vals in res.items():
        typed_file = ROOT / "research/eval/results/retrieval" / f"D3_full__{lang}.jsonl"
        typed = {json.loads(l)["id"]: json.loads(l)["metrics"]["recall@5"]
                 for l in typed_file.read_text(encoding="utf-8").splitlines() if "metrics" in json.loads(l)}
        ids = [qid for qid, _ in vals]
        out[f"{lang}_{mode}"] = {"n": len(vals),
                                 "recall5_ocr": round(mean(v for _, v in vals), 4),
                                 "recall5_typed": round(mean(typed[i] for i in ids), 4)}
    return out


def main() -> None:
    man = {json.loads(l)["id"]: json.loads(l) for l in (SET / "manifest.jsonl").read_text(encoding="utf-8").splitlines()}
    outs = [json.loads(l) for l in OUTS.read_text(encoding="utf-8").splitlines()]
    rows = []
    for o in outs:
        m = man[o["id"]]
        ref, hyp = norm(m["gt"]), norm(o["ocr"])
        rows.append({**m, "ocr_norm": hyp, "seconds": o["seconds"], "error": o["error"],
                     "cer": jiwer.cer(ref, hyp) if hyp else 1.0,
                     "wer": jiwer.wer(ref, hyp) if hyp else 1.0,
                     "word_recall": word_recall(ref, hyp)})

    groups = defaultdict(list)
    for r in rows:
        groups[(r["part"], r["lang"], r["mode"])].append(r)
    summary = {"ocr": {}}
    for (part, lang, mode), rs in sorted(groups.items()):
        summary["ocr"][f"{part}_{lang}_{mode}"] = {
            "n": len(rs), "cer": round(mean(r["cer"] for r in rs), 4), "wer": round(mean(r["wer"] for r in rs), 4),
            "word_recall": round(mean(r["word_recall"] for r in rs), 4),
            "median_seconds": sorted(r["seconds"] for r in rs)[len(rs) // 2],
            "errors": sum(1 for r in rs if r["error"])}
    b_rows = [r for r in rows if r["part"] == "B"]
    if b_rows:
        summary["retrieval_D3"] = asyncio.run(retrieval_impact(b_rows))
    (ROOT / "research/eval/ocr/ocr_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
