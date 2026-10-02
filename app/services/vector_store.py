"""
vector_store.py
---------------
Local FAISS vector store (offline).

Stores:
  - FAISS index on disk
  - Parallel metadata list (JSON) mapping vector row -> chunk payload

We use cosine similarity by:
  - generating normalized embeddings (see services/embeddings.py)
  - using an inner-product FAISS index (IndexFlatIP)
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.core.config import settings
from app.services.document_loader import DocChunk

logger = logging.getLogger(__name__)


def _store_dir() -> Path:
    return Path(settings.faiss_dir)


def _index_path() -> Path:
    return _store_dir() / "index.faiss"


def _meta_path() -> Path:
    return _store_dir() / "meta.json"


def _ensure_dir() -> None:
    _store_dir().mkdir(parents=True, exist_ok=True)


def _new_index(dim: int) -> faiss.Index:
    # Inner product index; with normalized vectors this equals cosine similarity.
    return faiss.IndexFlatIP(dim)


def ensure_store(reset: bool = False) -> None:
    """
    Ensure the FAISS store directory exists.
    If reset=True, remove existing index/metadata to rebuild from scratch.
    """
    _ensure_dir()
    if reset:
        if _index_path().exists():
            _index_path().unlink()
        if _meta_path().exists():
            _meta_path().unlink()


def _load_index_and_meta() -> tuple[faiss.Index, list[dict[str, Any]]]:
    if _index_path().exists() and _meta_path().exists():
        index = faiss.read_index(str(_index_path()))
        meta = json.loads(_meta_path().read_text(encoding="utf-8"))
        return index, meta

    index = _new_index(settings.embedding_dim)
    meta: list[dict[str, Any]] = []
    return index, meta


def _save(index: faiss.Index, meta: list[dict[str, Any]]) -> None:
    faiss.write_index(index, str(_index_path()))
    _meta_path().write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def upsert_chunks(chunks: list[DocChunk], vectors: list[list[float]]) -> int:
    """
    Add all chunks to the FAISS index and persist metadata.

    Notes:
      - This implementation appends; ingestion uses reset=True to rebuild cleanly.
      - vectors must be the same length/order as chunks.
    """
    if not chunks:
        return 0
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must have the same length")

    index, meta = _load_index_and_meta()

    vec_np = np.asarray(vectors, dtype=np.float32)
    if vec_np.ndim != 2 or vec_np.shape[1] != settings.embedding_dim:
        raise ValueError(
            f"Expected vectors of shape (N, {settings.embedding_dim}), got {vec_np.shape}"
        )

    before = index.ntotal
    index.add(vec_np)

    # Store payload per vector row. Keep only what's needed for RAG + citations.
    for c in chunks:
        meta.append(
            {
                "domain": c.domain,
                "source": c.source,
                "text": c.text,
            }
        )

    _save(index, meta)

    added = int(index.ntotal - before)
    logger.info(f"FAISS upsert complete: added={added}, total={index.ntotal}")
    return added


def search_similar(query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
    """
    Search the FAISS index and return top_k chunks with payload + score.
    """
    index, meta = _load_index_and_meta()
    if index.ntotal == 0:
        return []

    q = np.asarray([query_vector], dtype=np.float32)
    if q.shape[1] != settings.embedding_dim:
        raise ValueError(
            f"Expected query_vector dim {settings.embedding_dim}, got {q.shape[1]}"
        )

    scores, ids = index.search(q, top_k)
    results: list[dict[str, Any]] = []

    for score, idx in zip(scores[0].tolist(), ids[0].tolist()):
        if idx == -1:
            continue
        payload = meta[idx] if 0 <= idx < len(meta) else {}
        results.append(
            {
                "score": float(score),
                "domain": payload.get("domain", "Unknown"),
                "source": payload.get("source", "Unknown"),
                "text": payload.get("text", ""),
            }
        )

    return results

