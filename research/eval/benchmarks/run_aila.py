"""
External benchmark: AILA 2019 Task 2 (statute retrieval, FIRE 2019; CC BY 4.0).

The 50 AILA queries are real Supreme Court case facts (anonymised, written by lawyers, not
by us). A relevant AILA statute counts as retrievable from our corpus when
  (a) at least half of its word 4-grams occur in one corpus section (map_aila.py), in which
      case relevance is scored against the AILA statute's own text, or
  (b) it is an IPC/CrPC provision that the BNS/BNSS re-enacted with revised wording, matched
      by hand in MANUAL below (title and text checked), in which case relevance is scored
      against the corpus section that re-enacts it.
Relevance then uses the 6-gram coverage rule of the main evaluation (metrics.py), applied to
alphanumeric word tokens only, because the AILA texts space punctuation differently from the
corpus ("clause ( 1 )"); with this normalisation all 55 retained statutes are coverable by some
chunk of every index (52 with the unnormalised rule). Window chunks are scored on the same footing. Queries without
any retrievable relevant statute are dropped. This is a subset of AILA, so the numbers are
not comparable with the official AILA leaderboard.

  python research/eval/benchmarks/run_aila.py --configs A0_original B1_statute D3_full
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "eval"))

from configs import CONFIGS  # noqa: E402
import metrics  # noqa: E402
from metrics import bootstrap_ci, gold_signature, mean, per_question_metrics  # noqa: E402

from app.services.rag_chain import retrieve  # noqa: E402

BEN = ROOT / "research" / "eval" / "benchmarks"
RAW = BEN / "aila2019_raw"
OUT = ROOT / "research" / "eval" / "results"
MIN_CONTAIN = 0.5
# hand-checked re-enactments with revised wording (containment 0.25-0.5); title and text read
MANUAL = {"S54": "BNS:351", "S141": "BNS:137", "S165": "BNS:317", "S181": "BNS:74",
          "S144": "BNSS:218", "S179": "BNSS:218", "S146": "BNSS:193", "S170": "BNSS:144",
          "S78": "BNSS:528", "S149": "BNSS:483"}


_W = re.compile(r"[a-z0-9]+")


def _norm_words(text: str) -> list[str]:
    text = re.sub(r"^\[[^\]]*\]\s*", "", text)
    text = re.sub(r"\b\d+\s*\[", " ", text)  # footnote markers such as 1[
    return [w for w in _W.findall(text.lower()) if not w.isdigit()]


metrics._norm_words = _norm_words  # AILA only: token-normalised coverage (see module docstring)


def corpus_sections() -> dict[str, str]:
    meta = json.loads((ROOT / "research/eval/indexes/statute_e5/meta.json").read_text(encoding="utf-8"))
    sec: dict[str, str] = defaultdict(str)
    for c in meta:
        if c.get("act") and c.get("section"):
            sec[f"{c['act']}:{c['section']}"] += " " + c["text"]
    return sec


def build() -> list[dict]:
    mapping = json.loads((BEN / "aila_mapping.json").read_text(encoding="utf-8"))
    sec = corpus_sections()
    gold_text = {}
    for sid, m in mapping.items():
        if sid in MANUAL:
            gold_text[sid] = sec[MANUAL[sid]]
        elif m["containment"] >= MIN_CONTAIN:
            lines = (RAW / "Object_statutes" / f"{sid}.txt").read_text(encoding="utf-8", errors="replace").splitlines()
            gold_text[sid] = " ".join(lines[1:]).removeprefix("Desc:").strip()
    rel = defaultdict(list)
    for line in (RAW / "relevance_judgments_statutes.txt").read_text().splitlines():
        q, _, s, r = line.split()
        if r == "1":
            rel[q].append(s)
    queries = []
    for line in (RAW / "Query_doc.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        qid, text = line.split("||", 1)
        gold = [s for s in rel[qid] if s in gold_text]
        queries.append({"id": qid, "question": text.strip(), "relevant_all": rel[qid], "gold": gold,
                        "gold_texts": [gold_text[s] for s in gold]})
    return queries


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["A0_original", "B1_statute", "B2_statute_hybrid", "D3_full"])
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    qs = build()
    kept = [q for q in qs if q["gold"]]
    n_rel = sum(len(q["relevant_all"]) for q in qs)
    n_kept = sum(len(q["gold"]) for q in kept)
    print(f"AILA: {len(kept)}/{len(qs)} queries with a retrievable relevant statute; "
          f"{n_kept}/{n_rel} relevance judgements retained")
    summ_path = OUT / "aila_summary.json"
    summary = json.loads(summ_path.read_text()) if summ_path.exists() and "--fresh" not in sys.argv else {}
    summary["_dataset"] = {"queries": len(kept), "queries_total": len(qs), "judgements": n_kept,
                           "judgements_total": n_rel,
                           "mean_query_words": round(mean(len(q["question"].split()) for q in kept), 1)}
    for name in args.configs:
        cfg = CONFIGS[name]["cfg"]
        rows, per = [], []
        for q in kept:
            hits = await retrieve(q["question"], cfg, {})
            m = per_question_metrics([h["text"] for h in hits], [gold_signature(t) for t in q["gold_texts"]])
            per.append(m)
            rows.append({"id": q["id"], "gold": q["gold"], "metrics": m,
                         "top_score": hits[0].get("rerank_score", hits[0].get("score")),
                         "ranked": [{"act": h.get("act", ""), "section": h.get("section", "")} for h in hits]})
        (OUT / "retrieval" / f"{name}__aila.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        s = {"n": len(per)}
        for k in ("recall@5", "mrr@10", "ndcg@10"):
            v = [m[k] for m in per]
            lo, hi = bootstrap_ci(v)
            s[k] = {"mean": round(mean(v), 4), "ci95": [round(lo, 4), round(hi, 4)]}
        summary[name] = s
        summ_path.write_text(json.dumps(summary, indent=1))
        print(f"{name:22s} R@5={s['recall@5']['mean']:.3f}  MRR@10={s['mrr@10']['mean']:.3f}  "
              f"nDCG@10={s['ndcg@10']['mean']:.3f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
