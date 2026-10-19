"""
Expert audit of claim-level citation support (revision 2, comment M4).

The 52 statements of results/claims_audit_sheet.csv (sampled with up to 20 per LLM-judge label)
were labelled by a legal expert: S/P/N (cited section supports / partly / not) and Y/N (statement
legally correct). The labels are stored in results/claims_expert_labels.txt, one line
"<item number> <S|P|N> <Y|N>" in sheet order. This script writes them into the sheet and compares
the expert with the two automatic judges. Rates over all 340 statements are re-weighted by the
sampling strata (LLM-judge label), because the sample over-represents NOT_SUPPORTED.

  python research/eval/expert_audit.py
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "research" / "eval" / "results"
SHEET = RES / "claims_audit_sheet.csv"
LABELS = RES / "claims_expert_labels.txt"
CLAIMS = RES / "claims_D3_full.jsonl"
ORDER = {"SUPPORTED": 2, "PARTIAL": 1, "NOT_SUPPORTED": 0, "UNPARSED": 0}


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    labels = {}
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            k, s, y = line.split()
            labels[int(k)] = (s.upper(), y.upper())
    rows = list(csv.reader(SHEET.open(encoding="utf-8-sig")))
    head, body = rows[0], rows[1:]
    assert len(body) == len(labels) == 52, (len(body), len(labels))
    claims = {c["cid"]: c for c in map(json.loads, CLAIMS.read_text(encoding="utf-8").splitlines())}
    items = []
    for i, r in enumerate(body, 1):
        s, y = labels[i]
        r[5] = {"S": "supported", "P": "partial", "N": "not supported"}[s]
        r[6] = {"Y": "yes", "N": "no"}[y]
        c = claims[int(r[0])]
        judge = max(c["judge"].values(), key=lambda v: ORDER[v])
        nli = any(v["entail"] >= 0.5 for v in c["nli"].values())
        items.append({"n": i, "cid": c["cid"], "heading": c["heading"], "expert": s, "correct": y,
                      "judge": judge, "nli": nli, "act_mismatch": c["act_mismatch"],
                      "cited_exists": bool(r[4].strip())})
    with SHEET.open("w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([head] + body)

    exp_s = [x["expert"] == "S" for x in items]
    judge_s = [x["judge"] == "SUPPORTED" for x in items]
    nli_s = [x["nli"] for x in items]
    m = lambda v: round(sum(v) / len(v), 4)
    out = {"n": len(items),
           "expert": dict(Counter(x["expert"] for x in items)),
           "legally_correct": m([x["correct"] == "Y" for x in items]),
           "agreement_binary": {"llm_judge": m([a == b for a, b in zip(exp_s, judge_s)]),
                                "nli": m([a == b for a, b in zip(exp_s, nli_s)])},
           "kappa_binary": {"llm_judge": round(kappa(exp_s, judge_s), 4), "nli": round(kappa(exp_s, nli_s), 4)},
           "kappa_3way_llm": round(kappa([x["expert"] for x in items],
                                         [{"SUPPORTED": "S", "PARTIAL": "P"}.get(x["judge"], "N") for x in items]), 4)}
    # precision of each judge's "supported" against the expert
    out["llm_supported_confirmed_by_expert"] = m([e for e, j in zip(exp_s, judge_s) if j])
    out["nli_entailed_confirmed_by_expert"] = m([e for e, n in zip(exp_s, nli_s) if n]) if any(nli_s) else None
    # per LLM-judge stratum, then re-weighted to all 340 statements
    strata = defaultdict(list)
    for x in items:
        strata[x["judge"]].append(x)
    all_claims = list(claims.values())
    pop = Counter(max(c["judge"].values(), key=lambda v: ORDER[v]) for c in all_claims)
    out["by_llm_label"] = {k: {"n": len(v), "expert_supported": m([x["expert"] == "S" for x in v]),
                               "expert_correct": m([x["correct"] == "Y" for x in v]), "population": pop[k]}
                           for k, v in strata.items()}
    tot = sum(pop[k] for k in strata)
    out["weighted_expert_supported_all_340"] = round(sum(pop[k] * out["by_llm_label"][k]["expert_supported"]
                                                         for k in strata) / tot, 4)
    out["weighted_expert_correct_all_340"] = round(sum(pop[k] * out["by_llm_label"][k]["expert_correct"]
                                                       for k in strata) / tot, 4)
    out["nonexistent_citations_in_sample"] = sum(not x["cited_exists"] for x in items)
    out["act_mismatch_items"] = {"n": sum(x["act_mismatch"] for x in items),
                                 "expert_supported": m([x["expert"] == "S" for x in items if x["act_mismatch"]])
                                 if any(x["act_mismatch"] for x in items) else None}
    (RES / "claims_expert_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
