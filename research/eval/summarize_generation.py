"""Summarise research/eval/results/generation_<config>.jsonl into a table-ready JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
config = sys.argv[1] if len(sys.argv) > 1 else "D3_full"
rows = [json.loads(l) for l in (ROOT / f"research/eval/results/generation_{config}.jsonl").read_text(encoding="utf-8").splitlines()]

summary = {}
for system in sorted({r["system"] for r in rows}):
    ans = [r for r in rows if r["system"] == system and r["answerable"]]
    ooc = [r for r in rows if r["system"] == system and not r["answerable"]]
    cites = sum(r["n_citations"] for r in ans)
    summary[system] = {
        "n_answerable": len(ans), "n_out_of_corpus": len(ooc),
        "gold_section_cited": sum(r["cites_gold"] for r in ans) / len(ans),
        "answers_with_any_citation": sum(r["n_citations"] > 0 for r in ans) / len(ans),
        "citations_total": cites,
        "citations_existing_in_corpus": (sum(r["n_cite_in_corpus"] for r in ans) / cites) if cites else None,
        "citations_supported_by_context": (sum(r["n_cite_in_context"] for r in ans) / cites) if (cites and system == "rag") else None,
        "mentions_repealed_IPC_CrPC": sum(r["mentions_repealed_code"] for r in ans + ooc) / len(ans + ooc),
        "out_of_corpus_declined": (sum(r["says_not_found"] for r in ooc) / len(ooc)) if ooc else None,
        "median_seconds": sorted(r["seconds"] for r in ans + ooc)[len(ans + ooc) // 2],
    }
out = ROOT / f"research/eval/results/generation_summary_{config}.json"
out.write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
