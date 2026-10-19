"""
Claim-level citation support (revision 2, comment M4).

The E4 citation-reference check only confirms that a cited section was retrieved. This
script tests whether the cited provision actually SUPPORTS the sentence that cites it.

  claim  : every answer sentence that carries at least one [ACT s.N] citation
  NLI    : cross-encoder/nli-deberta-v3-base; premise = the cited section's text (in
           overlapping 200-word windows, max entailment), hypothesis = the sentence without
           tags. A claim-citation pair is "entailed" when P(entailment) >= 0.5.
  judge  : Mistral 7B (temperature 0) labels each pair SUPPORTED / PARTIAL / NOT_SUPPORTED.
           The judge is the same model that wrote the answers, so it may be lenient; the
           NLI model is independent of the generator.
  act    : flags sentences that cite a BNS/BNSS/CPA section but name the repealed IPC/CrPC
           or the 1986 Consumer Protection Act.
A claim is supported when at least one of its citations supports it. An audit sheet with a
stratified sample is written for expert labelling (claims_audit_sheet.csv).

  python research/eval/check_claims.py nli      # NLI only (no Ollama)
  python research/eval/check_claims.py judge    # LLM judge (Ollama), resumable
  python research/eval/check_claims.py report   # summary + audit sheet
"""

from __future__ import annotations

import asyncio
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import app  # noqa: E402,F401  (sets HF_HOME from .env: model downloads go to D:, not the full C:)
RES = ROOT / "research" / "eval" / "results"
GEN = RES / "generation_r2_D3_full.jsonl"
CLAIMS = RES / "claims_D3_full.jsonl"
SUMMARY = RES / "claims_summary_D3_full.json"
SHEET = RES / "claims_audit_sheet.csv"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"

_CIT = re.compile(r"\[?\b([A-Z]{2,6})\s*s\.\s*(\d{1,3}[A-Z]{0,2})\b\]?")
_HEAD = re.compile(r"^(Situation Identified|Relevant Laws|Legal Information|What You Can Do|Important Notes):?\s*", re.I)
_OLD = re.compile(r"\bIPC\b|Indian Penal Code|\bCrPC\b|Cr\.P\.C|Code of Criminal Procedure|\b1986\b", re.I)


def section_texts() -> dict[str, str]:
    meta = json.loads((ROOT / "research/eval/indexes/statute_e5/meta.json").read_text(encoding="utf-8"))
    sec: dict[str, str] = defaultdict(str)
    for c in meta:
        if c.get("act") and c.get("section"):
            sec[f"{c['act']} s.{c['section']}"] += " " + re.sub(r"^\[[^\]]*\]\s*", "", c["text"])
    return dict(sec)


def extract_claims() -> list[dict]:
    claims = []
    for row in map(json.loads, GEN.read_text(encoding="utf-8").splitlines()):
        heading = ""
        for line in row["answer"].splitlines():
            m = _HEAD.match(line.strip())
            if m:
                heading = m.group(1).title()
                line = line.strip()[m.end():]
            for sent in re.split(r"(?<=[.;])\s+(?=[A-Z(])", line.strip(" -*•\t")):
                cites = list(dict.fromkeys(f"{a} s.{s}" for a, s in _CIT.findall(sent)))
                text = re.sub(r"\s+", " ", _CIT.sub("", sent)).strip(" ,:;-()")
                if cites and len(text.split()) >= 4:
                    claims.append({"qid": row["id"], "heading": heading, "claim": text, "raw": sent.strip(),
                                   "citations": cites, "in_context": [c in row["context"] for c in cites]})
    for i, c in enumerate(claims):
        c["cid"] = i
    return claims


def windows(text: str, size: int = 200, step: int = 150) -> list[str]:
    w = text.split()
    return [" ".join(w[i:i + size]) for i in range(0, max(1, len(w) - 50), step)] or [text]


def phase_nli() -> None:
    from sentence_transformers import CrossEncoder

    sec = section_texts()
    claims = extract_claims()
    model = CrossEncoder(NLI_MODEL)
    ent_idx = [k.lower() for k in model.config.id2label.values()].index("entailment")
    con_idx = [k.lower() for k in model.config.id2label.values()].index("contradiction")
    for c in claims:
        c["nli"] = {}
        for cit in c["citations"]:
            if cit not in sec:
                c["nli"][cit] = {"entail": 0.0, "contra": 0.0, "missing": True}
                continue
            probs = model.predict([(w, c["claim"]) for w in windows(sec[cit])], apply_softmax=True)
            c["nli"][cit] = {"entail": round(float(probs[:, ent_idx].max()), 4),
                             "contra": round(float(probs[:, con_idx].max()), 4)}
        c["act_mismatch"] = bool(_OLD.search(c["raw"])) and any(x.split()[0] in ("BNS", "BNSS", "CPA")
                                                                 for x in c["citations"])
    CLAIMS.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in claims), encoding="utf-8")
    print(f"{len(claims)} claims from {len({c['qid'] for c in claims})} answers; NLI done")


_JUDGE = ("You check whether a legal provision supports a statement.\n\nPROVISION ({cit}):\n{text}\n\n"
          "STATEMENT: {claim}\n\nDoes the provision text support the statement? Answer with exactly one word: "
          "SUPPORTED (the provision states or directly implies it), PARTIAL (some of it is supported, some is "
          "not or goes beyond the text), or NOT_SUPPORTED (the provision does not say this or says something "
          "different).")


async def phase_judge() -> None:
    from app.core.config import settings
    from app.services.llm_client import chat_complete

    settings.llm_provider = "ollama"
    sec = section_texts()
    claims = [json.loads(l) for l in CLAIMS.read_text(encoding="utf-8").splitlines()]
    for n, c in enumerate(claims):
        c.setdefault("judge", {})
        for cit in c["citations"]:
            if cit in c["judge"]:
                continue
            if cit not in sec:
                c["judge"][cit] = "NOT_SUPPORTED"
                continue
            text = " ".join(sec[cit].split()[:900])
            out = await chat_complete([{"role": "user", "content": _JUDGE.format(cit=cit, text=text, claim=c["claim"])}],
                                      temperature=0.0, max_tokens=8)
            u = out.strip().upper()
            c["judge"][cit] = "NOT_SUPPORTED" if "NOT" in u else "PARTIAL" if "PARTIAL" in u else \
                "SUPPORTED" if "SUPPORT" in u else "UNPARSED"
        if n % 10 == 0:
            CLAIMS.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in claims), encoding="utf-8")
            print(f"judged {n + 1}/{len(claims)}", flush=True)
    CLAIMS.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in claims), encoding="utf-8")


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def phase_report() -> None:
    claims = [json.loads(l) for l in CLAIMS.read_text(encoding="utf-8").splitlines()]
    gens = [json.loads(l) for l in GEN.read_text(encoding="utf-8").splitlines()]
    order = {"SUPPORTED": 2, "PARTIAL": 1, "NOT_SUPPORTED": 0, "UNPARSED": 0}
    for c in claims:
        c["nli_ok"] = any(v["entail"] >= 0.5 for v in c["nli"].values())
        c["judge_best"] = max((c.get("judge") or {"-": "UNPARSED"}).values(), key=lambda v: order[v])
    n = len(claims)
    jl = Counter(c["judge_best"] for c in claims)
    judge_ok = [c["judge_best"] == "SUPPORTED" for c in claims]
    judge_ok_lenient = [c["judge_best"] in ("SUPPORTED", "PARTIAL") for c in claims]
    nli_ok = [c["nli_ok"] for c in claims]
    by_q = defaultdict(list)
    for c in claims:
        by_q[c["qid"]].append(c)
    s = {
        "answers": len(gens), "answers_with_claims": len(by_q), "claims": n,
        "claims_per_answer": round(n / max(1, len(by_q)), 2),
        "gold_section_cited": round(sum(g["cites_gold"] for g in gens) / len(gens), 4),
        "citations_in_context": round(sum(all(c["in_context"]) for c in claims) / n, 4),
        "nli_entailed": round(sum(nli_ok) / n, 4),
        "nli_contradicted": round(sum(any(v["contra"] >= 0.5 for v in c["nli"].values()) for c in claims) / n, 4),
        "judge": {k: round(v / n, 4) for k, v in jl.items()},
        "judge_supported_or_partial": round(sum(judge_ok_lenient) / n, 4),
        "both_support": round(sum(a and b for a, b in zip(nli_ok, judge_ok)) / n, 4),
        "neither_support": round(sum(not a and not b for a, b in zip(nli_ok, judge_ok_lenient)) / n, 4),
        "agreement_nli_vs_judge": round(sum(a == b for a, b in zip(nli_ok, judge_ok)) / n, 4),
        "kappa_nli_vs_judge": round(kappa(nli_ok, judge_ok), 4),
        "answers_all_claims_supported_judge": round(sum(all(c["judge_best"] == "SUPPORTED" for c in v)
                                                        for v in by_q.values()) / len(by_q), 4),
        "answers_with_unsupported_claim_judge": round(sum(any(c["judge_best"] == "NOT_SUPPORTED" for c in v)
                                                          for v in by_q.values()) / len(by_q), 4),
        "act_name_mismatch_claims": sum(c["act_mismatch"] for c in claims),
        "act_name_mismatch_answers": len({c["qid"] for c in claims if c["act_mismatch"]}),
        "by_heading": {h: {"n": len(v), "judge_supported": round(sum(c["judge_best"] == "SUPPORTED" for c in v) / len(v), 3),
                           "nli_entailed": round(sum(c["nli_ok"] for c in v) / len(v), 3)}
                       for h, v in sorted(defaultdict(list, {h: [c for c in claims if c["heading"] == h]
                                                             for h in {c["heading"] for c in claims}}).items())},
    }
    SUMMARY.write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))

    # audit sheet: up to 20 claims per judge label, random but reproducible
    sec = section_texts()
    rng = random.Random(0)
    sample = []
    for lab in ("SUPPORTED", "PARTIAL", "NOT_SUPPORTED"):
        pool = [c for c in claims if c["judge_best"] == lab]
        sample += rng.sample(pool, min(20, len(pool)))
    rng.shuffle(sample)
    with SHEET.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "question_id", "statement", "cited_section", "section_text (first 1500 chars)",
                    "EXPERT: supported / partial / not supported", "EXPERT: is the statement legally correct? (yes/no)",
                    "EXPERT: comment"])
        for c in sample:
            cit = c["citations"][0]
            w.writerow([c["cid"], c["qid"], c["claim"], cit, sec.get(cit, "")[:1500], "", "", ""])
    print(f"audit sheet: {len(sample)} claims -> {SHEET}")


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "report"
    if phase == "nli":
        phase_nli()
    elif phase == "judge":
        asyncio.run(phase_judge())
    else:
        phase_report()
