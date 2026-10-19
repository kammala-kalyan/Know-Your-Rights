"""
Map the 197 AILA 2019 statutes (Task 2, FIRE 2019; CC BY 4.0) onto sections of our corpus.

AILA statutes are given only as title + text, without Act or section number. Most are
IPC sections or Constitution articles. The BNS re-enacted most IPC provisions with the
same wording, so each AILA statute is matched to the corpus section whose text contains
the largest share of its word 4-grams (containment). A match is accepted when the
containment is at least MIN_CONTAIN; accepted matches are written with their score so they
can be checked by hand (benchmarks/aila_mapping.json).

  python research/eval/benchmarks/map_aila.py
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "research" / "eval" / "benchmarks" / "aila2019_raw"
META = ROOT / "research" / "eval" / "indexes" / "statute_e5" / "meta.json"
OUT = ROOT / "research" / "eval" / "benchmarks" / "aila_mapping.json"
MIN_CONTAIN = 0.5
N = 4
_TAG = re.compile(r"^\[[A-Z]+ s\.[0-9A-Z]+\]\s*")
_W = re.compile(r"[a-z0-9]+")


def words(t: str) -> list[str]:
    t = re.sub(r"\b\d+\s*\[", " ", t)  # footnote markers such as 1[
    return [w for w in _W.findall(_TAG.sub("", t).lower()) if not w.isdigit()]


def grams(ws: list[str]) -> set[tuple[str, ...]]:
    return {tuple(ws[i:i + N]) for i in range(len(ws) - N + 1)}


def main() -> None:
    sections: dict[tuple[str, str], str] = defaultdict(str)
    for c in json.loads(META.read_text(encoding="utf-8")):
        if c.get("act") and c.get("section"):
            sections[(c["act"], c["section"])] += " " + c["text"]
    sec_grams = {k: grams(words(v)) for k, v in sections.items()}
    inv = defaultdict(set)
    for k, g in sec_grams.items():
        for x in g:
            inv[x].add(k)

    out = {}
    for f in sorted(RAW.glob("Object_statutes/S*.txt"), key=lambda p: int(p.stem[1:])):
        lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        title = lines[0].removeprefix("Title:").strip()
        desc = " ".join(lines[1:]).removeprefix("Desc:").strip()
        g = grams(words(desc))
        count = defaultdict(int)
        for x in g:
            for k in inv.get(x, ()):
                count[k] += 1
        best = max(count, key=count.get) if count else None
        score = count[best] / len(g) if best and g else 0.0
        out[f.stem] = {"title": title, "match": f"{best[0]}:{best[1]}" if best and score >= MIN_CONTAIN else None,
                       "best": f"{best[0]}:{best[1]}" if best else None, "containment": round(score, 3),
                       "n_grams": len(g)}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    acc = [v for v in out.values() if v["match"]]
    by_act = defaultdict(int)
    for v in acc:
        by_act[v["match"].split(":")[0]] += 1
    print(f"{len(acc)}/{len(out)} AILA statutes mapped (containment >= {MIN_CONTAIN}): {dict(by_act)}")


if __name__ == "__main__":
    main()
