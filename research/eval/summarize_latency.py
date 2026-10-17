"""
Median / p95 seconds per pipeline stage from timings stored by run_retrieval.py and
run_generation.py.

  python research/eval/summarize_latency.py A0_original B2_statute_hybrid D3_full
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def main() -> None:
    out = {}
    for cfg in sys.argv[1:]:
        p = ROOT / "research" / "eval" / "results" / "retrieval" / f"{cfg}__en.jsonl"
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
        # Drop the first query: it includes model loading.
        rows = rows[1:]
        stages = {}
        for st in ("embed", "search", "rerank"):
            xs = [r["timings"].get(st, 0.0) for r in rows]
            stages[st] = {"median": round(pct(xs, 0.5), 3), "p95": round(pct(xs, 0.95), 3)}
        out[cfg] = stages
    gen = ROOT / "research" / "eval" / "results" / "generation_D3_full.jsonl"
    if gen.exists():
        rows = [json.loads(l) for l in gen.read_text(encoding="utf-8").splitlines()]
        for system in ("no_retrieval", "rag"):
            xs = [r["timings"].get("generate", 0.0) for r in rows if r["system"] == system and "generate" in r["timings"]]
            tot = [r["seconds"] for r in rows if r["system"] == system]
            if xs:
                out[f"generate_{system}"] = {"median": round(pct(xs, 0.5), 2), "p95": round(pct(xs, 0.95), 2),
                                             "end_to_end_median": round(pct(tot, 0.5), 2)}
    (ROOT / "research" / "eval" / "results" / "latency_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
