"""
Larger generation run for the claim-level support study (revision 2, comment M4).

RAG answers (D3_full context, Mistral 7B, temperature 0) for every answerable TEST question
of the original set (39) and of the extended set (46). The prompt, context format and
citation extraction are those of run_generation2.py, so the 13-question study in the paper
is a subset of the same procedure.

  python research/eval/run_generation_r2.py retrieve   # retrieval models only, saves contexts
  python research/eval/run_generation_r2.py generate   # Ollama only, resumable
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "eval"))

if len(sys.argv) > 1 and sys.argv[1] == "generate":
    import types  # keep torch out of the generate phase so Ollama gets the memory

    for name, attrs in {"app.services.embeddings": ("embed_single", "embed_texts"),
                        "app.services.reranker": ("rerank",),
                        "app.services.vector_store": ("search_bm25", "search_hybrid", "search_similar")}.items():
        mod = types.ModuleType(name)
        for a in attrs:
            setattr(mod, a, None)
        sys.modules[name] = mod

CONFIG = "D3_full"
DATA = ROOT / "research" / "eval" / "dataset"
RES = ROOT / "research" / "eval" / "results"
CTX = RES / f"generation_r2_contexts_{CONFIG}.json"
OUT = RES / f"generation_r2_{CONFIG}.jsonl"


def questions() -> list[dict]:
    rows = []
    for name in ("questions_en.jsonl", "questions_ext.jsonl"):
        for line in (DATA / name).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["answerable"] and r["split"] == "test":
                rows.append(r)
    return rows


async def phase_retrieve() -> None:
    from configs import CONFIGS
    from app.services.rag_chain import retrieve

    cfg = replace(CONFIGS[CONFIG]["cfg"], final_k=5)
    ctx = json.loads(CTX.read_text(encoding="utf-8")) if CTX.exists() else {}
    for q in questions():
        if q["id"] in ctx:
            continue
        hits = await retrieve(q["question_en"], cfg, {})
        ctx[q["id"]] = [{k: h.get(k, "") for k in ("act", "section", "domain", "source", "text")} for h in hits]
        CTX.write_text(json.dumps(ctx, ensure_ascii=False), encoding="utf-8")
        print("retrieved", q["id"], [(h["act"], h["section"]) for h in hits], flush=True)


async def phase_generate() -> None:
    from app.core.config import settings
    from app.services.llm_client import chat_complete
    from app.services.rag_chain import _SYSTEM_PROMPT, _format_hit, extract_citations

    settings.llm_provider = "ollama"
    ctx = json.loads(CTX.read_text(encoding="utf-8"))
    done = {json.loads(l)["id"] for l in OUT.read_text(encoding="utf-8").splitlines()} if OUT.exists() else set()
    with OUT.open("a", encoding="utf-8") as f:
        for q in questions():
            if q["id"] in done:
                continue
            hits = ctx[q["id"]]
            sys_prompt = _SYSTEM_PROMPT.format(context="\n\n---\n\n".join(_format_hit(h) for h in hits))
            t0 = time.perf_counter()
            answer = await chat_complete([{"role": "system", "content": sys_prompt},
                                          {"role": "user", "content": q["question_en"]}],
                                         temperature=0.0, max_tokens=450)
            cites = extract_citations(answer)
            gold = {(g["act"], g["section"]) for g in q["gold"]}
            row = {"id": q["id"], "question": q["question_en"], "gold": [f"{a} s.{s}" for a, s in gold],
                   "answer": answer, "citations": [f"{a} s.{s}" for a, s in cites],
                   "context": [f"{h['act']} s.{h['section']}" for h in hits],
                   "cites_gold": bool(gold & set(cites)), "seconds": round(time.perf_counter() - t0, 1)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{q['id']} cites={row['citations']} gold={row['cites_gold']} {row['seconds']}s", flush=True)


if __name__ == "__main__":
    asyncio.run(phase_retrieve() if sys.argv[1:] == ["retrieve"] else phase_generate())
