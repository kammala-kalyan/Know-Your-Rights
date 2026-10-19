"""
Paired bootstrap test pooled over the six Indian languages (144 question-language pairs),
for the leave-one-out ablation (revision 2). Per-language tests have only 24 questions.

  python research/eval/significance_pooled.py L1_no_sections D3_full
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "eval"))
from metrics import mean, paired_bootstrap_p  # noqa: E402

LANGS = ["hi", "te", "ta", "kn", "bn", "mr"]


def load(cfg, lang):
    p = ROOT / "research/eval/results/retrieval" / f"{cfg}__{lang}.jsonl"
    return {r["id"]: r["metrics"] for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if "metrics" in r}


def main():
    a, b = sys.argv[1], sys.argv[2]
    xa, xb = {k: [] for k in ("recall@5", "mrr@10")}, {k: [] for k in ("recall@5", "mrr@10")}
    for lang in LANGS:
        A, B = load(a, lang), load(b, lang)
        for i in sorted(set(A) & set(B)):
            for k in xa:
                xa[k].append(A[i][k]); xb[k].append(B[i][k])
    out = {"a": a, "b": b, "lang": "pooled_6", "n": len(xa["recall@5"])}
    for k in xa:
        out[k] = {"a": round(mean(xa[k]), 4), "b": round(mean(xb[k]), 4),
                  "diff": round(mean(xb[k]) - mean(xa[k]), 4), "p": round(paired_bootstrap_p(xb[k], xa[k]), 4)}
    print(json.dumps(out))
    with (ROOT / "research/eval/results/significance_pooled.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
