"""
Evaluate the English pivot for Indian-language questions (configuration D3+P).

For each translated question: IndicTrans2 translates it to English; candidates are
retrieved with both the original and the English question (D3 pipeline, no reranking),
merged, and reranked against the English question. Reports Recall@5 / MRR@10 and the
abstention behaviour with the English-calibrated threshold, per language.

  python research/eval/run_pivot.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "eval"))

from configs import CONFIGS  # noqa: E402
from metrics import gold_signature, mean, per_question_metrics  # noqa: E402

from app.services.rag_chain import retrieve  # noqa: E402
from app.services.reranker import rerank  # noqa: E402
from app.services.translator import LANG_CODES, _translate_batch  # noqa: E402

DATA = ROOT / "research" / "eval" / "dataset"
OUT = ROOT / "research" / "eval" / "results"
NAMES = {"hi": "Hindi", "te": "Telugu", "ta": "Tamil", "kn": "Kannada", "bn": "Bengali", "mr": "Marathi"}
NATIVE = "--native" in sys.argv  # native-speaker-validated questions (native_review.py)
QFILE = "questions_multilingual_native.jsonl" if NATIVE else "questions_multilingual.jsonl"
TKEY = "translations_native" if NATIVE else "translations"
SUFFIX = "-nat" if NATIVE else ""
TAU = json.loads((OUT / "abstention_D3_full.json").read_text())["dev"]["threshold"]


def translations() -> dict[str, str]:
    cache = DATA / "indictrans_to_en.json"
    tr = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    rows = [json.loads(l) for l in (DATA / QFILE).read_text(encoding="utf-8").splitlines()]
    for lang, name in NAMES.items():
        todo = [r for r in rows if f"{r['id']}:{lang}{SUFFIX}" not in tr]
        if todo:
            outs = _translate_batch([r[TKEY][lang] for r in todo], "eng_Latn", src=LANG_CODES[name])
            for r, o in zip(todo, outs):
                tr[f"{r['id']}:{lang}{SUFFIX}"] = o
            cache.write_text(json.dumps(tr, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"translated {len(todo)} {name} questions", flush=True)
    return tr


async def main() -> None:
    tr = translations()
    cfg = CONFIGS["D3_full"]["cfg"]
    cand_cfg = replace(cfg, use_rerank=False, final_k=cfg.retrieve_k)
    gold_texts = json.loads((DATA / "gold_section_texts.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (DATA / QFILE).read_text(encoding="utf-8").splitlines()]

    summary = {"tau": TAU}
    for lang in NAMES:
        out_rows, ans, ooc = [], [], []
        for r in rows:
            q, q_en = r[TKEY][lang], tr[f"{r['id']}:{lang}{SUFFIX}"]
            native = await retrieve(q, cand_cfg, {})
            english = await retrieve(q_en, cand_cfg, {})
            union = list({h["id"]: h for h in native + english}.values())
            hits = await rerank(q_en, union, 10, cfg.reranker_model)
            top = hits[0]["rerank_score"] if hits else float("-inf")
            row = {"id": r["id"], "lang": lang, "answerable": r["answerable"], "query_en": q_en, "top_score": top,
                   "ranked": [{"act": h.get("act", ""), "section": h.get("section", ""),
                               "score": h.get("rerank_score")} for h in hits]}
            if r["answerable"]:
                sigs = [gold_signature(gold_texts[f"{g['act']}:{g['section']}"]) for g in r["gold"]]
                row["metrics"] = per_question_metrics([h["text"] for h in hits], sigs)
                ans.append(row)
            else:
                ooc.append(row)
            out_rows.append(row)
        (OUT / "retrieval" / f"D3P_pivot__{lang}{SUFFIX}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out_rows), encoding="utf-8")
        summary[lang] = {
            "recall@5": round(mean(x["metrics"]["recall@5"] for x in ans), 4),
            "mrr@10": round(mean(x["metrics"]["mrr@10"] for x in ans), 4),
            "ooc_declined": sum(x["top_score"] < TAU for x in ooc), "n_ooc": len(ooc),
            "answerable_declined": sum(x["top_score"] < TAU for x in ans), "n_answerable": len(ans),
        }
        print(lang, summary[lang], flush=True)
    (OUT / f"pivot_summary{SUFFIX}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
