"""
AILA 2019 Task 2 in its OFFICIAL setting (Bhattacharya et al., FIRE 2019; CC BY 4.0), so our
retrieval components can be compared with the published runs.

Candidates are the 197 AILA statutes (title + description), queries are the 40 test queries
AILA_Q11-Q50 (Q1-Q10 were the training queries), and runs are scored with MAP, P@10 and
reciprocal rank over the full ranking of the 197 statutes, as in the overview paper (best
published run: MAP 0.1566, P@10 0.0975, reciprocal rank 0.281).

Section-aware parsing (E2) does not apply here because the candidates are already single
provisions; the comparison isolates the encoders, BM25 fusion (E3) and the rerankers.
Rerankers rescore the top 20 fused candidates, as in the pipeline; the rest keep fusion order.

  python research/eval/benchmarks/aila_official.py
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import app  # noqa: E402,F401  (sets HF_HOME from .env: model downloads go to D:, not the full C:)
RAW = ROOT / "research" / "eval" / "benchmarks" / "aila2019_raw"
OUT = ROOT / "research" / "eval" / "results" / "aila_official.json"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
ME5 = "intfloat/multilingual-e5-small"
MS_MARCO = "cross-encoder/ms-marco-MiniLM-L-6-v2"
M_RERANK = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
_TOKEN = re.compile(r"\w+")  # as in app/services/vector_store.py
RRF_K, RERANK_K = 60, 20


def load():
    stat = {}
    for f in sorted(RAW.glob("Object_statutes/S*.txt"), key=lambda p: int(p.stem[1:])):
        lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        title = lines[0].removeprefix("Title:").strip()
        desc = " ".join(lines[1:]).removeprefix("Desc:").strip()
        stat[f.stem] = f"{title}. {desc}"
    rel = defaultdict(set)
    for line in (RAW / "relevance_judgments_statutes.txt").read_text().splitlines():
        q, _, s, r = line.split()
        if r == "1":
            rel[q].add(s)
    queries = {}
    for line in (RAW / "Query_doc.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        qid, text = line.split("||", 1)
        if int(qid.split("Q")[-1]) >= 11:
            queries[qid] = text.strip()
    return stat, rel, queries


def ap(ranking, relevant):
    hits, s = 0, 0.0
    for i, d in enumerate(ranking, 1):
        if d in relevant:
            hits += 1
            s += hits / i
    return s / len(relevant) if relevant else 0.0


def evaluate(rankings, rel):
    m = {"MAP": [], "P@10": [], "recip_rank": [], "R@10": []}
    for q, r in rankings.items():
        g = rel[q]
        m["MAP"].append(ap(r, g))
        m["P@10"].append(sum(d in g for d in r[:10]) / 10)
        m["R@10"].append(sum(d in g for d in r[:10]) / len(g))
        m["recip_rank"].append(next((1 / i for i, d in enumerate(r, 1) if d in g), 0.0))
    return {k: round(float(np.mean(v)), 4) for k, v in m.items()}


def main() -> None:
    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder, SentenceTransformer

    stat, rel, queries = load()
    ids = list(stat)
    docs = [stat[i] for i in ids]
    qids = [q for q in queries if rel[q]]

    bm = BM25Okapi([_TOKEN.findall(d.lower()) for d in docs])
    rank = {"BM25": {q: [ids[i] for i in np.argsort(-bm.get_scores(_TOKEN.findall(queries[q].lower())))] for q in qids}}

    for name, model, qp, pp in (("MiniLM dense", MINILM, "", ""), ("m-E5 dense", ME5, "query: ", "passage: ")):
        st = SentenceTransformer(model, device="cpu")
        st.max_seq_length = min(st.max_seq_length or 512, 1024)  # as in app/services/embeddings.py
        D = st.encode([pp + d for d in docs], normalize_embeddings=True, batch_size=16)
        Q = st.encode([qp + queries[q] for q in qids], normalize_embeddings=True, batch_size=8)
        rank[name] = {q: [ids[i] for i in np.argsort(-(D @ Q[k]))] for k, q in enumerate(qids)}

    def rrf(a, b):
        out = {}
        for q in qids:
            s = defaultdict(float)
            for r in (a[q], b[q]):
                for i, d in enumerate(r[:50], 1):
                    s[d] += 1 / (RRF_K + i)
            top = sorted(s, key=s.get, reverse=True)
            out[q] = top + [d for d in a[q] if d not in s]
        return out

    rank["MiniLM + BM25 (RRF)"] = rrf(rank["MiniLM dense"], rank["BM25"])
    rank["m-E5 + BM25 (RRF)"] = rrf(rank["m-E5 dense"], rank["BM25"])
    for label, base, rr in (("B2: MiniLM+BM25, MS-MARCO rerank", "MiniLM + BM25 (RRF)", MS_MARCO),
                            ("L5: m-E5+BM25, MS-MARCO rerank", "m-E5 + BM25 (RRF)", MS_MARCO),
                            ("D3: m-E5+BM25, mMARCO rerank", "m-E5 + BM25 (RRF)", M_RERANK)):
        ce = CrossEncoder(rr, device="cpu")
        rank[label] = {}
        for q in qids:
            cand = rank[base][q][:RERANK_K]
            sc = ce.predict([(queries[q], stat[d]) for d in cand])
            rank[label][q] = [cand[i] for i in np.argsort(-sc)] + rank[base][q][RERANK_K:]

    res = {"n_queries": len(qids), "n_statutes": len(ids),
           "published_best": {"MAP": 0.1566, "P@10": 0.0975, "recip_rank": 0.281, "run": "thuir_legal_2"},
           "runs": {k: evaluate(v, rel) for k, v in rank.items()}}
    OUT.write_text(json.dumps(res, indent=1))
    for k, v in res["runs"].items():
        print(f"{k:36s} MAP={v['MAP']:.4f} P@10={v['P@10']:.4f} RR={v['recip_rank']:.3f} R@10={v['R@10']:.3f}", flush=True)


if __name__ == "__main__":
    main()
