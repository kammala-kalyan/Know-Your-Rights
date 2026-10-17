"""
Calibrate the E4 abstention threshold on the DEV split and report it on the TEST split.

Uses the top reranker score already stored by run_retrieval.py, so no LLM is needed.
The threshold maximises balanced accuracy (mean of: share of answerable questions
answered, share of out-of-corpus questions abstained) on dev.

  python research/eval/calibrate_abstention.py --config D3_full
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def rates(rows: list[dict], thr: float) -> dict:
    ans = [r for r in rows if r["answerable"]]
    out = [r for r in rows if not r["answerable"]]
    answered = sum(r["top_score"] >= thr for r in ans)
    abstained = sum(r["top_score"] < thr for r in out)
    abstained_wrong = len(ans) - answered
    precision = abstained / (abstained + abstained_wrong) if (abstained + abstained_wrong) else float("nan")
    return {
        "threshold": round(thr, 4),
        "n_answerable": len(ans), "n_out_of_corpus": len(out),
        "answer_rate_answerable": round(answered / len(ans), 4),
        "abstain_recall_out_of_corpus": round(abstained / len(out), 4),
        "abstain_precision": round(precision, 4),
        "balanced_accuracy": round(0.5 * (answered / len(ans) + abstained / len(out)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    path = ROOT / "research" / "eval" / "results" / "retrieval" / f"{args.config}__en.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "test"]

    candidates = sorted({r["top_score"] for r in dev})
    mids = [(a + b) / 2 for a, b in zip(candidates, candidates[1:])] or candidates
    best = max(mids, key=lambda t: (rates(dev, t)["balanced_accuracy"], -abs(t)))

    result = {"config": args.config, "dev": rates(dev, best), "test": rates(test, best)}
    out = ROOT / "research" / "eval" / "results" / f"abstention_{args.config}.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
