"""
Automatic back-translation consistency check of the machine-translated test questions
(revision 2, comment M2). This is NOT a native-speaker validation; it flags translations whose
meaning may have drifted, so that native reviewers can start with them.

Each translated question was translated back to English by IndicTrans2 (indic->en, the same
model the English pivot uses; dataset/indictrans_to_en.json). The back-translation is compared
with the original English question by
  - semantic similarity: cosine of all-MiniLM-L6-v2 sentence embeddings
  - chrF: character n-gram F-score (n = 1..6, beta = 2), implemented here
A translation is flagged when cosine < 0.80. The script also relates the score to retrieval:
D3 Recall@5 on flagged vs unflagged questions.

  python research/eval/backtranslation_check.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import app  # noqa: E402,F401  (HF_HOME from .env)

DATA = ROOT / "research" / "eval" / "dataset"
RES = ROOT / "research" / "eval" / "results"
LANGS = ["hi", "te", "ta", "kn", "bn", "mr"]
FLAG = 0.80


def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    hyp, ref = " ".join(hyp.lower().split()), " ".join(ref.lower().split())
    ps, rs = [], []
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        m = sum((h & r).values())
        ps.append(m / max(1, sum(h.values())))
        rs.append(m / max(1, sum(r.values())))
    p, r = sum(ps) / n, sum(rs) / n
    return 0.0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def main() -> None:
    from sentence_transformers import SentenceTransformer

    rows = [json.loads(l) for l in (DATA / "questions_multilingual.jsonl").read_text(encoding="utf-8").splitlines()]
    back = json.loads((DATA / "indictrans_to_en.json").read_text(encoding="utf-8"))
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    recall = {}
    for lang in LANGS:
        for r in map(json.loads, (RES / "retrieval" / f"D3_full__{lang}.jsonl").read_text(encoding="utf-8").splitlines()):
            if "metrics" in r:
                recall[(r["id"], lang)] = r["metrics"]["recall@5"]
    items = []
    for r in rows:
        for lang in LANGS:
            items.append({"id": r["id"], "lang": lang, "answerable": r["answerable"], "en": r["question_en"],
                          "translation": r["translations"][lang], "back": back[f"{r['id']}:{lang}"]})
    E = model.encode([x["en"] for x in items], normalize_embeddings=True)
    B = model.encode([x["back"] for x in items], normalize_embeddings=True)
    for x, e, b in zip(items, E, B):
        x["cosine"] = round(float(e @ b), 4)
        x["chrf"] = round(chrf(x["back"], x["en"]), 4)
        x["flag"] = x["cosine"] < FLAG

    by = defaultdict(list)
    for x in items:
        by[x["lang"]].append(x)
    m = lambda v: round(sum(v) / len(v), 4) if v else None
    summary = {"threshold": FLAG, "per_lang": {}, "retrieval": {}}
    for lang, xs in by.items():
        summary["per_lang"][lang] = {"n": len(xs), "cosine": m([x["cosine"] for x in xs]),
                                     "chrf": m([x["chrf"] for x in xs]), "flagged": sum(x["flag"] for x in xs)}
    ans = [x for x in items if x["answerable"]]
    for flag in (True, False):
        v = [recall[(x["id"], x["lang"])] for x in ans if x["flag"] == flag]
        summary["retrieval"]["flagged" if flag else "not_flagged"] = {"n": len(v), "D3_recall@5": m(v)}
    summary["overall"] = {"n": len(items), "cosine": m([x["cosine"] for x in items]),
                          "chrf": m([x["chrf"] for x in items]), "flagged": sum(x["flag"] for x in items)}
    (RES / "backtranslation_summary.json").write_text(json.dumps(summary, indent=1))
    with (RES / "backtranslation_items.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "lang", "english", "translation", "back_translation", "cosine", "chrF", "flagged"])
        for x in sorted(items, key=lambda x: x["cosine"]):
            w.writerow([x["id"], x["lang"], x["en"], x["translation"], x["back"], x["cosine"], x["chrf"], x["flag"]])
    print(json.dumps(summary, indent=1))
    for x in sorted(items, key=lambda x: x["cosine"])[:8]:
        print(f"{x['id']} {x['lang']} cos={x['cosine']:.2f} | EN: {x['en'][:70]} | BACK: {x['back'][:70]}")


if __name__ == "__main__":
    main()
