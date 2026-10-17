"""
Print LaTeX table rows straight from the result files, so numbers in the paper are
never typed by hand.

  python research/eval/make_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research" / "eval" / "results"


def f3(x: float) -> str:
    return f"{x:.3f}".lstrip("0") if x < 1 else f"{x:.3f}"


def ci(m: dict) -> str:
    lo, hi = m["ci95"]
    return f"{f3(m['mean'])} [{f'{lo:.2f}'.lstrip('0')},{f'{hi:.2f}'.lstrip('0')}]"


summ = json.loads((R / "retrieval_summary.json").read_text())

print("% Table II rows (English, all 58)")
for cfg, label in [("D1_m_dense", "D1 m-E5"), ("D2_m_dense_mrerank", "D2 + m-rerank"), ("D3_full", "D3 full")]:
    s = summ.get(f"{cfg}__en")
    if s:
        a = s["all"]
        print(f"{label} & {ci(a['recall@5'])} & {ci(a['mrr@10'])} & {ci(a['ndcg@10'])} \\\\")

print("\n% Table III rows (Recall@5, 24 answerable parallel questions)")
# English column restricted to the 24 questions that were translated
ml_ids = {json.loads(l)["id"] for l in (ROOT / "research/eval/dataset/questions_multilingual.jsonl").read_text(encoding="utf-8").splitlines()}


def r5_subset(cfg: str, lang: str) -> str:
    p = R / "retrieval" / f"{cfg}__{lang}.jsonl"
    if not p.exists():
        return "--"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    vals = [r["metrics"]["recall@5"] for r in rows if "metrics" in r and r["id"] in ml_ids]
    return f3(sum(vals) / len(vals)) if vals else "--"


for cfg, label, en_cfg in [("A0_original", "A0 original", "A0_original"),
                           ("B2_statute_hybrid", "B2 sections+hybrid", "B2_statute_hybrid"),
                           ("C1_translate_route", "C1 translate route", "B2_statute_hybrid"),
                           ("D1_m_dense", "D1 m-E5", "D1_m_dense"),
                           ("D3_full", "D3 full", "D3_full")]:
    cells = [r5_subset(en_cfg, "en")] + [r5_subset(cfg, l) for l in ("hi", "te", "ta", "kn", "bn", "mr")]
    print(f"{label} & " + " & ".join(cells) + " \\\\")

for name in ("abstention_D3_full.json", "latency_summary.json", "generation_summary_D3_full.json"):
    p = R / name
    print(f"\n% {name}")
    print(p.read_text() if p.exists() else "(missing)")

sig = R / "significance.jsonl"
if sig.exists():
    print("\n% significance")
    print(sig.read_text())
