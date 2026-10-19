"""
Quality of the translated answers in the six Indian languages (revision 2, comment M2).

The system answers in English and translates the answer line by line with IndicTrans2,
keeping headings, list markers and citation tags out of the translation (app/services/translator).
For the 15 RAG answers whose questions belong to the parallel multilingual subset
(generation_r2_D3_full.jsonl), this script translates each answer into the six languages with
exactly that pipeline and checks automatically:

  citations   every [ACT s.N] tag of the English answer is present, unchanged, in the translation
  headings    the five English section headings are kept
  script      share of letters in the target script (the worker transliterates its internal
              Devanagari output to Telugu, Tamil, Kannada and Bengali)
  numbers     digit groups of each English line (years, amounts, section numbers) found in the
              translated line
  meaning     each translated line is translated back to English (IndicTrans2 indic->en) and
              compared with the English line by MiniLM cosine similarity; lines < 0.80 are flagged

It also writes one answer-review sheet per language (native_review/<lang>_answers.csv) for native
speakers to rate correctness and readability. Automatic checks are not native judgements.

  python research/eval/answer_translation_eval.py translate   # IndicTrans2 worker, ~30 min
  python research/eval/answer_translation_eval.py score
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import app  # noqa: E402,F401  (HF_HOME from .env)

DATA = ROOT / "research" / "eval" / "dataset"
RES = ROOT / "research" / "eval" / "results"
SHEETS = ROOT / "research" / "eval" / "native_review"
OUT = RES / "answers_translated.jsonl"
NAMES = {"hi": "Hindi", "te": "Telugu", "ta": "Tamil", "kn": "Kannada", "bn": "Bengali", "mr": "Marathi"}
SCRIPT = {"hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F), "bn": (0x0980, 0x09FF),
          "te": (0x0C00, 0x0C7F), "ta": (0x0B80, 0x0BFF), "kn": (0x0C80, 0x0CFF)}
_CITE = re.compile(r"\[[A-Z]{2,6}\s*s\.[^\]]*\]")
_NUM = re.compile(r"\d[\d,]*")
HEADINGS = ("Situation Identified:", "Relevant Laws:", "Legal Information:", "What You Can Do:", "Important Notes:")


def answers() -> list[dict]:
    ml = {json.loads(l)["id"] for l in (DATA / "questions_multilingual.jsonl").read_text(encoding="utf-8").splitlines()
          if json.loads(l)["answerable"]}
    return [g for g in map(json.loads, (RES / "generation_r2_D3_full.jsonl").read_text(encoding="utf-8").splitlines())
            if g["id"] in ml]


def translate() -> None:
    from app.services.translator import LANG_CODES, _translate_answer_sync, _translate_batch, _split_line

    done = {(r["id"], r["lang"]) for r in map(json.loads, OUT.read_text(encoding="utf-8").splitlines())} if OUT.exists() else set()
    with OUT.open("a", encoding="utf-8") as f:
        for g in answers():
            for lang, name in NAMES.items():
                if (g["id"], lang) in done:
                    continue
                tr = _translate_answer_sync(g["answer"], name)
                # back-translate the translated core of every line that was translated
                en_lines, tr_lines = g["answer"].split("\n"), tr.split("\n")
                pairs = []
                for e, t in zip(en_lines, tr_lines):
                    _, _, core_e, _ = _split_line(e)
                    _, _, core_t, _ = _split_line(t)
                    if re.search(r"[A-Za-z]{2,}", core_e) and core_t:
                        pairs.append((core_e, core_t))
                back = _translate_batch([t for _, t in pairs], "eng_Latn", src=LANG_CODES[name]) if pairs else []
                f.write(json.dumps({"id": g["id"], "lang": lang, "english": g["answer"], "translation": tr,
                                    "lines": [{"en": e, "tr": t, "back": b} for (e, t), b in zip(pairs, back)]},
                                   ensure_ascii=False) + "\n")
                f.flush()
                print(g["id"], lang, len(pairs), "lines", flush=True)


def score() -> None:
    from sentence_transformers import SentenceTransformer

    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines()]
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    lines = [(r, ln) for r in rows for ln in r["lines"]]
    E = model.encode([ln["en"] for _, ln in lines], normalize_embeddings=True, batch_size=64)
    B = model.encode([ln["back"] for _, ln in lines], normalize_embeddings=True, batch_size=64)
    for (r, ln), e, b in zip(lines, E, B):
        ln["cos"] = float(e @ b)
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        lang = r["lang"]
        ce, ct = Counter(_CITE.findall(r["english"])), Counter(_CITE.findall(r["translation"]))
        per[lang]["citations_kept"].append(sum((ce & ct).values()) / max(1, sum(ce.values())))
        per[lang]["answers_all_citations_kept"].append(float(ce <= ct))
        per[lang]["headings_kept"].append(sum(h in r["translation"] for h in HEADINGS if h in r["english"])
                                          / max(1, sum(h in r["english"] for h in HEADINGS)))
        lo, hi = SCRIPT[lang]
        body = _CITE.sub(" ", r["translation"])
        for h in HEADINGS:
            body = body.replace(h, " ")
        letters = [ch for ch in body if ch.isalpha()]
        per[lang]["target_script_share"].append(sum(lo <= ord(ch) <= hi for ch in letters) / max(1, len(letters)))
        for ln in r["lines"]:
            ne = Counter(_NUM.findall(ln["en"]))
            if ne:
                nt = Counter(_NUM.findall(ln["tr"]))
                per[lang]["numbers_kept"].append(sum((ne & nt).values()) / sum(ne.values()))
            per[lang]["line_cosine"].append(ln["cos"])
            per[lang]["lines_flagged"].append(float(ln["cos"] < 0.80))
    m = lambda v: round(sum(v) / len(v), 4) if v else None
    summary = {"answers": len({r["id"] for r in rows}), "translations": len(rows),
               "per_lang": {lang: {k: m(v) for k, v in d.items()} | {"n_lines": len(d["line_cosine"])}
                            for lang, d in per.items()}}
    allv = defaultdict(list)
    for d in per.values():
        for k, v in d.items():
            allv[k] += v
    summary["overall"] = {k: m(v) for k, v in allv.items()} | {"n_lines": len(allv["line_cosine"])}
    worst = sorted(((ln["cos"], r["id"], r["lang"], ln["en"][:90], ln["back"][:90]) for r, ln in lines))[:10]
    summary["worst_lines"] = [{"cos": round(c, 3), "id": i, "lang": l, "en": e, "back": b} for c, i, l, e, b in worst]
    (RES / "answer_translation_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))

    # native-speaker answer-review sheets
    for lang in NAMES:
        with (SHEETS / f"{lang}_answers.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["ID", "ENGLISH ANSWER", "TRANSLATED ANSWER",
                        "SAME MEANING AS ENGLISH? (yes / partly / no)", "READABLE? (1 = poor ... 5 = natural)",
                        "WRONG OR MISSING LEGAL FACT? (describe)", "REVIEWER"])
            for i, r in enumerate(x for x in rows if x["lang"] == lang):
                w.writerow([r["id"], r["english"], r["translation"], "", "", "",
                            "name, native language, city" if i == 0 else ""])


if __name__ == "__main__":
    {"translate": translate, "score": score}[sys.argv[1]]()
