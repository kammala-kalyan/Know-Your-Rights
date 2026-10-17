"""
Small answer-generation study with the local LLM (Ollama / Mistral 7B).

Systems:
  no_retrieval  - the same LLM answering from its own knowledge (no context)
  rag           - the chosen retrieval configuration with citations (E4), no abstention

Questions: the first N_ANS answerable TEST questions (in file order, which spans all
categories) plus the first N_OOC out-of-corpus TEST questions. Only automatic, reproducible
checks are computed; no human or LLM-judge ratings are claimed.

  python research/eval/run_generation.py --config D3_full --n-ans 16 --n-ooc 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "eval"))

from configs import CONFIGS  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.services.rag_chain import ABSTAIN_MESSAGE, RagConfig, answer_query, extract_citations  # noqa: E402

_OLD_CODES = re.compile(r"\bIPC\b|Indian Penal Code|\bCrPC\b|Cr\.P\.C|Code of Criminal Procedure", re.I)
_NOT_FOUND = re.compile(r"information not found in legal documents", re.I)


def corpus_sections() -> set[tuple[str, str]]:
    meta = json.loads((ROOT / "research/eval/indexes/statute_minilm/meta.json").read_text(encoding="utf-8"))
    return {(m["act"], m["section"]) for m in meta if m.get("act")}


def pick_questions(n_ans: int, n_ooc: int) -> list[dict]:
    rows = [json.loads(l) for l in (ROOT / "research/eval/dataset/questions_en.jsonl").read_text(encoding="utf-8").splitlines()]
    test = [r for r in rows if r["split"] == "test"]
    ans = [r for r in test if r["answerable"]]
    step = max(1, len(ans) // n_ans)
    return ans[::step][:n_ans] + [r for r in test if not r["answerable"]][:n_ooc]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="D3_full")
    ap.add_argument("--n-ans", type=int, default=16)
    ap.add_argument("--n-ooc", type=int, default=4)
    args = ap.parse_args()

    settings.llm_provider = "ollama"
    settings.query_rewrite = False  # paper experiments use the evaluated pipeline
    settings.relevance_check = False
    rag_cfg = replace(CONFIGS[args.config]["cfg"], final_k=5, abstain_threshold=None,
                      temperature=0.0, max_tokens=450)
    systems = {
        "no_retrieval": RagConfig(use_retrieval=False, temperature=0.0, max_tokens=450),
        "rag": rag_cfg,
    }
    in_corpus = corpus_sections()
    questions = pick_questions(args.n_ans, args.n_ooc)

    out_path = ROOT / "research" / "eval" / "results" / f"generation_{args.config}.jsonl"
    done = set()
    if out_path.exists():
        done = {(json.loads(l)["system"], json.loads(l)["id"]) for l in out_path.read_text(encoding="utf-8").splitlines()}

    with out_path.open("a", encoding="utf-8") as f:
        for q in questions:
            for sys_name, cfg in systems.items():
                if (sys_name, q["id"]) in done:
                    continue
                t0 = time.perf_counter()
                resp = await answer_query(q["question_en"], cfg=replace(cfg))
                cites = extract_citations(resp.answer)
                gold = {(g["act"], g["section"]) for g in q["gold"]}
                row = {
                    "system": sys_name, "id": q["id"], "answerable": q["answerable"],
                    "question": q["question_en"], "answer": resp.answer,
                    "citations": [f"{a} s.{s}" for a, s in cites],
                    "n_citations": len(cites),
                    "n_cite_in_corpus": sum((a, s) in in_corpus for a, s in cites),
                    "n_cite_in_context": (len(cites) - len(resp.invalid_citations)) if cfg.use_retrieval else 0,
                    "cites_gold": bool(gold & set(cites)),
                    "mentions_repealed_code": bool(_OLD_CODES.search(resp.answer)),
                    "says_not_found": bool(_NOT_FOUND.search(resp.answer)) or resp.answer == ABSTAIN_MESSAGE,
                    "seconds": round(time.perf_counter() - t0, 1),
                    "timings": resp.timings,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{sys_name:13s} {q['id']}  cites={row['citations']}  gold={row['cites_gold']}  {row['seconds']}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
