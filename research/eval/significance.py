"""
Paired bootstrap tests between retrieval configurations on the same questions.

  python research/eval/significance.py A0_original B1_statute --lang en
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "eval"))

from metrics import mean, paired_bootstrap_p  # noqa: E402


def load(cfg: str, lang: str) -> dict[str, dict]:
    p = ROOT / "research" / "eval" / "results" / "retrieval" / f"{cfg}__{lang}.jsonl"
    return {r["id"]: r["metrics"] for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if "metrics" in r}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--lang", default="en")
    args = ap.parse_args()
    A, B = load(args.a, args.lang), load(args.b, args.lang)
    ids = sorted(set(A) & set(B))
    out = {"a": args.a, "b": args.b, "lang": args.lang, "n": len(ids)}
    for k in ("recall@5", "mrr@10", "ndcg@10"):
        xa, xb = [A[i][k] for i in ids], [B[i][k] for i in ids]
        out[k] = {"a": round(mean(xa), 4), "b": round(mean(xb), 4),
                  "diff": round(mean(xb) - mean(xa), 4), "p": round(paired_bootstrap_p(xb, xa), 4)}
    print(json.dumps(out))
    res = ROOT / "research" / "eval" / "results" / "significance.jsonl"
    with res.open("a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
