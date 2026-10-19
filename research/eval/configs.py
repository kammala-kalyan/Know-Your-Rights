"""
Ablation configurations. Every configuration is a RagConfig plus the index it reads.

Naming: A0 is the original system as submitted at the implementation review. Each later
configuration changes one thing so effects can be attributed (E1-E4 in the paper).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.services.rag_chain import RagConfig  # noqa: E402

IDX = "research/eval/indexes"
MS_MARCO = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# BGE-M3 / bge-reranker-v2-m3 ran out of memory on the 16 GB test laptop, so the
# multilingual configurations use these smaller models.
M_RERANK = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
M_EMBED = "intfloat/multilingual-e5-small"
E5_Q, E5_P = "query: ", "passage: "
# Every configuration names its embedder, query prefix and reranker explicitly, so that the
# app's .env (which now defaults to multilingual-E5 for the deployed system) cannot change them.
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
_ML = dict(embedding_model=MINILM, query_prefix="")


def _cfg(**kw) -> RagConfig:
    kw.setdefault("retrieve_k", 20)
    kw.setdefault("final_k", 10)  # 10 so MRR@10 / nDCG@10 are defined; Recall@5 uses the top 5
    return RagConfig(**kw)


CONFIGS: dict[str, dict] = {
    "A0_original": dict(
        desc="Original system: 500-word windows, MiniLM, dense, MS-MARCO reranker",
        translate=False,
        cfg=_cfg(store_dir=f"{IDX}/window_minilm", retrieval_mode="dense", reranker_model=MS_MARCO, **_ML),
    ),
    "A1_no_rerank": dict(
        desc="Original system without reranking",
        translate=False,
        cfg=_cfg(store_dir=f"{IDX}/window_minilm", retrieval_mode="dense", use_rerank=False, **_ML),
    ),
    "A2_bm25": dict(
        desc="Lexical BM25 only over section chunks (reference point)",
        translate=False,
        cfg=_cfg(store_dir=f"{IDX}/statute_minilm", retrieval_mode="bm25", use_rerank=False, **_ML),
    ),
    "B1_statute": dict(
        desc="E2: section-aware chunks, MiniLM, dense, MS-MARCO reranker",
        translate=False,
        cfg=_cfg(store_dir=f"{IDX}/statute_minilm", retrieval_mode="dense", reranker_model=MS_MARCO, **_ML),
    ),
    "B2_statute_hybrid": dict(
        desc="E2+E3: section chunks, MiniLM + BM25 (RRF), MS-MARCO reranker",
        translate=False,
        cfg=_cfg(store_dir=f"{IDX}/statute_minilm", retrieval_mode="hybrid", reranker_model=MS_MARCO, **_ML),
    ),
    "C1_translate_route": dict(
        desc="E2+E3 with non-English queries translated to English by the local LLM first",
        translate=True,
        cfg=_cfg(store_dir=f"{IDX}/statute_minilm", retrieval_mode="hybrid", reranker_model=MS_MARCO, **_ML),
    ),
    "D1_m_dense": dict(
        desc="E1: section chunks, multilingual-E5-small dense, MS-MARCO reranker",
        translate=False,
        cfg=_cfg(store_dir=f"{IDX}/statute_e5", embedding_model=M_EMBED, query_prefix=E5_Q, retrieval_mode="dense",
                 reranker_model=MS_MARCO),
    ),
    "D2_m_dense_mrerank": dict(
        desc="E1: section chunks, multilingual-E5-small dense, multilingual mMARCO reranker",
        translate=False,
        cfg=_cfg(store_dir=f"{IDX}/statute_e5", embedding_model=M_EMBED, query_prefix=E5_Q, retrieval_mode="dense",
                 reranker_model=M_RERANK),
    ),
    "D3_full": dict(
        desc="Full: section chunks, multilingual-E5-small + BM25 (RRF), multilingual mMARCO reranker",
        translate=False,
        cfg=_cfg(store_dir=f"{IDX}/statute_e5", embedding_model=M_EMBED, query_prefix=E5_Q, retrieval_mode="hybrid",
                 reranker_model=M_RERANK),
    ),
    # Leave-one-out ablation (revision 2): each L* configuration removes exactly one
    # component from D3_full, so its difference to D3 is that component's contribution.
    # Removing hybrid fusion from D3 is D2_m_dense_mrerank above.
    "L1_no_sections": dict(
        desc="D3 without section-aware parsing: 500-word windows, m-E5 + BM25, mMARCO reranker",
        translate=False,
        cfg=_cfg(store_dir=f"{IDX}/window_e5", embedding_model=M_EMBED, query_prefix=E5_Q, retrieval_mode="hybrid",
                 reranker_model=M_RERANK),
    ),
    "L3_no_m_embed": dict(
        desc="D3 without the multilingual embedder: MiniLM + BM25, mMARCO reranker",
        translate=False,
        cfg=_cfg(store_dir=f"{IDX}/statute_minilm", retrieval_mode="hybrid", reranker_model=M_RERANK, **_ML),
    ),
    "L4_no_rerank": dict(
        desc="D3 without reranking: m-E5 + BM25 (RRF order)",
        translate=False,
        cfg=_cfg(store_dir=f"{IDX}/statute_e5", embedding_model=M_EMBED, query_prefix=E5_Q, retrieval_mode="hybrid",
                 use_rerank=False),
    ),
    "L5_en_rerank": dict(
        desc="D3 with the English-only MS-MARCO reranker instead of the multilingual one",
        translate=False,
        cfg=_cfg(store_dir=f"{IDX}/statute_e5", embedding_model=M_EMBED, query_prefix=E5_Q, retrieval_mode="hybrid",
                 reranker_model=MS_MARCO),
    ),
}
