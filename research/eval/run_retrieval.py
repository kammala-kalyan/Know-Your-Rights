"""
Retrieval ablation. No LLM is involved, so the run is deterministic.

  python research/eval/run_retrieval.py --configs A0_original B1_statute --langs en hi te

Per-question rankings are written to research/eval/results/retrieval/<config>__<lang>.jsonl and
a summary to research/eval/results/retrieval_summary.json (merged across runs).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "eval"))

from configs import CONFIGS  # noqa: E402
from metrics import bootstrap_ci, gold_signature, mean, per_question_metrics  # noqa: E402

from app.services.rag_chain import retrieve  # noqa: E402

DATA = ROOT / "research" / "eval" / "dataset"
OUT = ROOT / "research" / "eval" / "results"
LANGS = ["en", "hi", "te", "ta", "kn", "bn", "mr"]


def load_questions(lang: str) -> list[dict]:
    rows = []
    if lang in ("en", "ext"):  # "ext": the extended English test set (revision 2)
        name = "questions_en.jsonl" if lang == "en" else "questions_ext.jsonl"
        for line in (DATA / name).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            r["question"] = r["question_en"]
            rows.append(r)
    else:  # "hi-nat" etc.: the native-speaker-validated translations (native_review.py)
        native = lang.endswith("-nat")
        name = "questions_multilingual_native.jsonl" if native else "questions_multilingual.jsonl"
        for line in (DATA / name).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            r["question"] = r["translations_native" if native else "translations"][lang.removesuffix("-nat")]
            rows.append(r)
    return rows


def load_translations() -> dict[str, str]:
    p = DATA / "translated_to_en.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


async def run_one(name: str, lang: str, gold_texts: dict[str, str]) -> dict:
    spec = CONFIGS[name]
    cfg = spec["cfg"]
    questions = load_questions(lang)
    translations = load_translations() if (spec["translate"] and lang != "en") else {}

    out_path = OUT / "retrieval" / f"{name}__{lang}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows, per_q = [], []
    t0 = time.perf_counter()
    for q in questions:
        text = q["question"]
        if spec["translate"] and lang != "en":
            text = translations.get(f"{q['id']}:{lang}", text)
        timings: dict[str, float] = {}
        hits = await retrieve(text, cfg, timings)
        if not hits:
            raise RuntimeError(f"{name}: no results for {q['id']} - is the index at {cfg.store_dir} built?")
        top_score = hits[0].get("rerank_score", hits[0].get("score")) if hits else None
        row = {
            "id": q["id"], "lang": lang, "split": q["split"], "answerable": q["answerable"],
            "query_used": text, "top_score": top_score, "timings": timings,
            "ranked": [{"act": h.get("act", ""), "section": h.get("section", ""),
                        "score": h.get("rerank_score", h.get("score")), "text": h["text"][:300]}
                       for h in hits],
        }
        if q["answerable"]:
            sigs = [gold_signature(gold_texts[f"{g['act']}:{g['section']}"]) for g in q["gold"]]
            row["metrics"] = per_question_metrics([h["text"] for h in hits], sigs)
            per_q.append((q["split"], row["metrics"]))
        rows.append(row)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    summary = {"config": name, "lang": lang, "desc": spec["desc"],
               "seconds": round(time.perf_counter() - t0, 1)}
    for split in ("test", "dev", "all"):
        sel = [m for s, m in per_q if split == "all" or s == split]
        summary[split] = {"n": len(sel)}
        for key in ("recall@5", "mrr@10", "ndcg@10"):
            vals = [m[key] for m in sel]
            lo, hi = bootstrap_ci(vals)
            summary[split][key] = {"mean": round(mean(vals), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return summary


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--langs", nargs="+", default=["en"])
    args = ap.parse_args()

    gold_texts = json.loads((DATA / "gold_section_texts.json").read_text(encoding="utf-8"))
    summ_path = OUT / "retrieval_summary.json"
    all_sum = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    for name in args.configs:
        for lang in args.langs:
            s = await run_one(name, lang, gold_texts)
            all_sum[f"{name}__{lang}"] = s
            t = s["all"]
            print(f"{name:26s} {lang}  n={t['n']:3d}  R@5={t['recall@5']['mean']:.3f}  "
                  f"MRR@10={t['mrr@10']['mean']:.3f}  nDCG@10={t['ndcg@10']['mean']:.3f}  ({s['seconds']}s)")
            summ_path.write_text(json.dumps(all_sum, indent=1), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
