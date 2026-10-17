"""
Two-phase version of run_generation.py for memory-constrained machines.

  python research/eval/run_generation2.py retrieve   # loads retrieval models, saves contexts, exits
  python research/eval/run_generation2.py generate   # loads no ML models, only calls Ollama

The prompts, citation extraction and output schema are identical to run_generation.py /
rag_chain.answer_query, so summarize_generation.py works unchanged.
"""

from __future__ import annotations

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

if len(sys.argv) > 1 and sys.argv[1] == "generate":
    # The generate phase needs no retrieval models. Stub the modules that import
    # torch so the LLM gets all the memory (Ollama ran out of memory otherwise).
    import types

    for name, attrs in {
        "app.services.embeddings": ("embed_single", "embed_texts"),
        "app.services.reranker": ("rerank",),
        "app.services.vector_store": ("search_bm25", "search_hybrid", "search_similar"),
        "configs": (),
    }.items():
        mod = types.ModuleType(name)
        for a in attrs:
            setattr(mod, a, None)
        if name == "configs":
            mod.CONFIGS = {}
        sys.modules[name] = mod

from run_generation import _NOT_FOUND, _OLD_CODES, corpus_sections, pick_questions  # noqa: E402

CONFIG = "D3_full"
N_ANS, N_OOC = 10, 3
CTX = ROOT / "research" / "eval" / "results" / f"generation_contexts_{CONFIG}.json"
OUT = ROOT / "research" / "eval" / "results" / f"generation_{CONFIG}.jsonl"


async def phase_retrieve() -> None:
    from configs import CONFIGS
    from app.services.rag_chain import retrieve

    cfg = replace(CONFIGS[CONFIG]["cfg"], final_k=5)
    ctx = {}
    for q in pick_questions(N_ANS, N_OOC):
        timings: dict[str, float] = {}
        hits = await retrieve(q["question_en"], cfg, timings)
        ctx[q["id"]] = {"hits": [{k: h.get(k, "") for k in ("act", "section", "domain", "source", "text")} for h in hits],
                        "timings": timings}
        print("retrieved", q["id"], [(h["act"], h["section"]) for h in hits], flush=True)
    CTX.write_text(json.dumps(ctx, ensure_ascii=False), encoding="utf-8")


async def phase_generate() -> None:
    from app.core.config import settings
    from app.services.llm_client import chat_complete
    from app.services.rag_chain import _NO_CONTEXT_PROMPT, _SYSTEM_PROMPT, _format_hit, extract_citations

    settings.llm_provider = "ollama"
    ctx = json.loads(CTX.read_text(encoding="utf-8"))
    in_corpus = corpus_sections()
    done = set()
    if OUT.exists():
        done = {(r["system"], r["id"]) for r in map(json.loads, OUT.read_text(encoding="utf-8").splitlines())}

    with OUT.open("a", encoding="utf-8") as f:
        for q in pick_questions(N_ANS, N_OOC):
            hits = ctx[q["id"]]["hits"]
            for system in ("no_retrieval", "rag"):
                if (system, q["id"]) in done:
                    continue
                if system == "rag":
                    sys_prompt = _SYSTEM_PROMPT.format(context="\n\n---\n\n".join(_format_hit(h) for h in hits))
                else:
                    sys_prompt = _NO_CONTEXT_PROMPT
                msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q["question_en"]}]
                t0 = time.perf_counter()
                answer = await chat_complete(msgs, temperature=0.0, max_tokens=450)
                gen_s = time.perf_counter() - t0
                cites = extract_citations(answer)
                available = {(h["act"], h["section"]) for h in hits}
                gold = {(g["act"], g["section"]) for g in q["gold"]}
                timings = dict(ctx[q["id"]]["timings"]) if system == "rag" else {}
                timings["generate"] = gen_s
                row = {
                    "system": system, "id": q["id"], "answerable": q["answerable"],
                    "question": q["question_en"], "answer": answer,
                    "citations": [f"{a} s.{s}" for a, s in cites],
                    "n_citations": len(cites),
                    "n_cite_in_corpus": sum((a, s) in in_corpus for a, s in cites),
                    "n_cite_in_context": sum((a, s) in available for a, s in cites) if system == "rag" else 0,
                    "cites_gold": bool(gold & set(cites)),
                    "mentions_repealed_code": bool(_OLD_CODES.search(answer)),
                    "says_not_found": bool(_NOT_FOUND.search(answer)),
                    "seconds": round(gen_s + (sum(ctx[q["id"]]["timings"].values()) if system == "rag" else 0), 1),
                    "timings": timings,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{system:13s} {q['id']} cites={row['citations']} gold={row['cites_gold']} {row['seconds']}s", flush=True)


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "generate"
    asyncio.run(phase_retrieve() if phase == "retrieve" else phase_generate())
