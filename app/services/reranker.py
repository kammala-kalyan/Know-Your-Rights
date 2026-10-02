"""
reranker.py
-----------
Local cross-encoder re-ranking step (offline).

Model:
  cross-encoder/ms-marco-MiniLM-L-6-v2

Pipeline role:
  - FAISS gives fast approximate relevance (semantic similarity)
  - Cross-encoder re-ranks retrieved candidates for higher precision
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from sentence_transformers import CrossEncoder

from app.core.config import settings

logger = logging.getLogger(__name__)

_model: Optional[CrossEncoder] = None
_model_failed: bool = False


def _get_model() -> Optional[CrossEncoder]:
    global _model, _model_failed
    if _model_failed:
        return None
    if _model is None:
        try:
            _model = CrossEncoder(settings.local_reranker_model)
        except Exception as exc:
            logger.warning(
                "Could not load cross-encoder model %s (%s). Falling back to retrieval ranking.",
                settings.local_reranker_model,
                exc,
            )
            _model_failed = True
            return None
    return _model


def _rerank_sync(query: str, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not docs:
        return []
    try:
        model = _get_model()
        if model is None:
            return docs

        pairs = [(query, d.get("text", "")) for d in docs]
        scores = model.predict(pairs).tolist()

        out: list[dict[str, Any]] = []
        for d, s in zip(docs, scores):
            d2 = dict(d)
            d2["rerank_score"] = float(s)
            out.append(d2)

        out.sort(key=lambda x: x.get("rerank_score", float("-inf")), reverse=True)
        return out
    except Exception as exc:
        logger.warning(
            "Cross-encoder reranking failed (%s). Falling back to initial retrieval order.",
            exc,
        )
        return docs


async def rerank(query: str, docs: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
    """
    Re-rank candidate docs and return the best top_n.
    Falls back gracefully to original vector similarity order if reranker fails.
    """
    if not docs:
        return []
    ranked = await asyncio.to_thread(_rerank_sync, query, docs)
    return ranked[:top_n]


