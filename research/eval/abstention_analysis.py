"""
Abstention calibration analysis (revision 2, reviewer comment M6).

Compares calibration strategies for the E4 gate and reports the trade-off between
answering answerable questions and declining out-of-corpus ones. Uses the reranker
scores already stored by run_retrieval.py / run_pivot.py, so no model is run.

Evaluation protocols
  split : calibrate on the original dev split, report on the test split (as in the paper)
  cv    : repeated stratified 5-fold cross-validation over all English questions
          (50 repeats); every question is scored out of fold, so all 73 questions are
          used for testing and no single small dev split decides the threshold

Strategies
  ba_max    threshold on the top score maximising balanced accuracy (the paper's method)
  cov90     split-conformal: the largest threshold that keeps >= 90% of calibration
            answerable questions answered (finite-sample corrected quantile)
  cost75    maximises 0.75 * answer rate + 0.25 * decline rate (answering is preferred)
  margin    ba_max on the margin between the first and second reranker scores
  logreg    class-balanced logistic regression on (top score, margin, mean of top five)

  python research/eval/abstention_analysis.py --config D3_full
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "research" / "eval" / "results"
LANGS = ["hi", "te", "ta", "kn", "bn", "mr"]


def load(config: str, lang: str) -> list[dict]:
    p = RES / "retrieval" / f"{config}__{lang}.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        s = [h["score"] for h in r["ranked"]]
        r["f"] = [s[0], s[0] - s[1], float(np.mean(s[:5]))]
    return rows


# --- strategies: each returns predict(rows) -> list[bool] (True = answer) ----------------

def _best_threshold(vals, labels, w=0.5):
    cand = sorted(set(vals))
    mids = [(a + b) / 2 for a, b in zip(cand, cand[1:])] or cand
    pos = sum(labels)
    neg = len(labels) - pos

    def obj(t):
        ans = sum(v >= t for v, y in zip(vals, labels) if y) / pos
        dec = sum(v < t for v, y in zip(vals, labels) if not y) / neg
        return w * ans + (1 - w) * dec

    return max(mids, key=lambda t: (obj(t), -abs(t)))


def fit(strategy: str, cal: list[dict]):
    y = [r["answerable"] for r in cal]
    if strategy in ("ba_max", "cost75", "margin"):
        k = 1 if strategy == "margin" else 0
        t = _best_threshold([r["f"][k] for r in cal], y, 0.75 if strategy == "cost75" else 0.5)
        return lambda rows: [r["f"][k] >= t for r in rows], t
    if strategy == "cov90":
        s = sorted(r["f"][0] for r in cal if r["answerable"])
        i = max(0, math.floor(0.10 * (len(s) + 1)) - 1)
        t = s[i] - 1e-9
        return lambda rows: [r["f"][0] >= t for r in rows], t
    if strategy == "logreg":
        X = np.array([r["f"] for r in cal])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        m = LogisticRegression(class_weight="balanced").fit((X - mu) / sd, y)
        return lambda rows: list(m.predict((np.array([r["f"] for r in rows]) - mu) / sd).astype(bool)), None
    raise ValueError(strategy)


STRATEGIES = ["ba_max", "cov90", "cost75", "margin", "logreg"]


def score(rows: list[dict], answered: list[bool]) -> dict:
    ans = [a for r, a in zip(rows, answered) if r["answerable"]]
    ooc = [a for r, a in zip(rows, answered) if not r["answerable"]]
    ar = sum(ans) / len(ans)
    dr = sum(not a for a in ooc) / len(ooc)
    return {"answer_rate": round(ar, 4), "decline_rate": round(dr, 4), "balanced_acc": round((ar + dr) / 2, 4),
            "n_answerable": len(ans), "n_ooc": len(ooc)}


def cv(rows: list[dict], strategy: str, folds=5, repeats=50) -> dict:
    out = []
    for rep in range(repeats):
        rng = random.Random(rep)
        pos = [i for i, r in enumerate(rows) if r["answerable"]]
        neg = [i for i, r in enumerate(rows) if not r["answerable"]]
        rng.shuffle(pos), rng.shuffle(neg)
        fold_of = {}
        for lst in (pos, neg):
            for j, i in enumerate(lst):
                fold_of[i] = j % folds
        pred = [None] * len(rows)
        for f in range(folds):
            cal = [r for i, r in enumerate(rows) if fold_of[i] != f]
            te = [i for i in range(len(rows)) if fold_of[i] == f]
            p, _ = fit(strategy, cal)
            for i, a in zip(te, p([rows[i] for i in te])):
                pred[i] = a
        out.append(score(rows, pred))
    agg = {}
    for k in ("answer_rate", "decline_rate", "balanced_acc"):
        v = [o[k] for o in out]
        agg[k] = {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4)}
    return agg


def tradeoff(rows: list[dict], k: int = 0) -> list[dict]:
    """Answer rate vs decline rate for every threshold (the full operating curve)."""
    vals = sorted({r["f"][k] for r in rows})
    pts = []
    for t in [vals[0] - 1] + [(a + b) / 2 for a, b in zip(vals, vals[1:])] + [vals[-1] + 1]:
        s = score(rows, [r["f"][k] >= t for r in rows])
        pts.append({"threshold": round(t, 4), "answer_rate": s["answer_rate"], "decline_rate": s["decline_rate"]})
    return pts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="D3_full")
    args = ap.parse_args()
    rows = load(args.config, "en")
    y = [r["answerable"] for r in rows]
    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "test"]

    res = {"config": args.config, "n": len(rows), "n_answerable": sum(y), "n_ooc": len(y) - sum(y),
           "auroc": {"top_score": round(roc_auc_score(y, [r["f"][0] for r in rows]), 4),
                     "margin": round(roc_auc_score(y, [r["f"][1] for r in rows]), 4),
                     "mean_top5": round(roc_auc_score(y, [r["f"][2] for r in rows]), 4)},
           "split": {}, "cv": {}, "multilingual_transfer": {}}
    for s in STRATEGIES:
        p, t = fit(s, dev)
        res["split"][s] = {"threshold": None if t is None else round(t, 4), **score(test, p(test))}
        res["cv"][s] = cv(rows, s)
        print(f"{s:8s} split BA={res['split'][s]['balanced_acc']:.3f}  "
              f"cv ans={res['cv'][s]['answer_rate']['mean']:.3f} dec={res['cv'][s]['decline_rate']['mean']:.3f} "
              f"BA={res['cv'][s]['balanced_acc']['mean']:.3f}±{res['cv'][s]['balanced_acc']['sd']:.3f}")

    # thresholds fitted on all English questions, applied unchanged to translated queries
    for cfg in (args.config, "D3P_pivot") if args.config == "D3_full" else (args.config,):
        res["multilingual_transfer"][cfg] = {}
        for s in ("ba_max", "cov90", "cost75"):
            p, t = fit(s, rows)
            per = {}
            for lang in LANGS:
                f = RES / "retrieval" / f"{cfg}__{lang}.jsonl"
                if f.exists():
                    lr = load(cfg, lang)
                    per[lang] = score(lr, p(lr))
            if per:
                res["multilingual_transfer"][cfg][s] = {
                    "threshold": round(t, 4),
                    "answer_rate": round(float(np.mean([v["answer_rate"] for v in per.values()])), 4),
                    "decline_rate": round(float(np.mean([v["decline_rate"] for v in per.values()])), 4),
                    "per_lang": per}

    res["tradeoff_top_score"] = tradeoff(rows, 0)
    (RES / f"abstention_analysis_{args.config}.json").write_text(json.dumps(res, indent=1))
    print("AUROC", res["auroc"])
    for cfg, v in res["multilingual_transfer"].items():
        for s, w in v.items():
            print(f"transfer {cfg:10s} {s:7s} ans={w['answer_rate']:.3f} dec={w['decline_rate']:.3f}")


if __name__ == "__main__":
    main()
