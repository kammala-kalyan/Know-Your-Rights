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

Every function takes an optional ``store_dir`` so that several indexes (different
chunking or embedding models) can live side by side for ablation experiments.
Loaded indexes are cached in memory and reloaded when the files change.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.services.document_loader import DocChunk

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _store_dir(store_dir: str | Path | None = None) -> Path:
    return Path(store_dir or settings.faiss_dir)


def _index_path(store_dir: str | Path | None = None) -> Path:
    return _store_dir(store_dir) / "index.faiss"


def _meta_path(store_dir: str | Path | None = None) -> Path:
    return _store_dir(store_dir) / "meta.json"


def ensure_store(reset: bool = False, store_dir: str | Path | None = None) -> None:
    """
    Ensure the FAISS store directory exists.
    If reset=True, remove existing index/metadata to rebuild from scratch.
    """
    _store_dir(store_dir).mkdir(parents=True, exist_ok=True)
    if reset:
        for path in (_index_path(store_dir), _meta_path(store_dir)):
            if path.exists():
                path.unlink()
        _CACHE.pop(str(_store_dir(store_dir)), None)


@dataclass
class _Loaded:
    stamp: tuple[float, float]
    index: faiss.Index
    meta: list[dict[str, Any]]
    bm25: BM25Okapi | None = None


_CACHE: dict[str, _Loaded] = {}


def _stamp(store_dir: str | Path | None) -> tuple[float, float]:
    return (_index_path(store_dir).stat().st_mtime, _meta_path(store_dir).stat().st_mtime)


def _load(store_dir: str | Path | None = None) -> _Loaded | None:
    key = str(_store_dir(store_dir))
    if not (_index_path(store_dir).exists() and _meta_path(store_dir).exists()):
        return None
    stamp = _stamp(store_dir)
    cached = _CACHE.get(key)
    if cached and cached.stamp == stamp:
        return cached
    meta = json.loads(_meta_path(store_dir).read_text(encoding="utf-8"))
    if settings.exclude_bill_commentary:
        _strip_bill_commentary(meta)
    loaded = _Loaded(
        stamp=stamp,
        index=faiss.read_index(str(_index_path(store_dir))),
        meta=meta,
    )
    _CACHE[key] = loaded
    return loaded


_COMMENTARY = re.compile(r"STATEMENT OF OBJECTS AND REASONS", re.IGNORECASE)


def _strip_bill_commentary(meta: list[dict[str, Any]]) -> None:
    """
    Gazette PDFs append the Bill's "Statement of Objects and Reasons" and "Notes on Clauses"
    after the last section, and the parser files that commentary under the last section
    number (e.g. 12 chunks of "COW s.69"). It is not law, so cut each chunk at the heading
    and mark the commentary chunks that follow it as excluded from search.
    """
    in_commentary: tuple[str, str] | None = None
    dropped = 0
    for m in meta:
        key = (m.get("act", ""), m.get("section", ""))
        if in_commentary is not None and key == in_commentary:
            m["excluded"] = True
            dropped += 1
            continue
        in_commentary = None
        hit = _COMMENTARY.search(m.get("text", ""))
        if hit and key[0]:
            m["text"] = m["text"][: hit.start()].rstrip()
            in_commentary = key
    if dropped:
        logger.info("Excluded %d Bill-commentary chunks from search", dropped)


def _save(index: faiss.Index, meta: list[dict[str, Any]], store_dir: str | Path | None) -> None:
    faiss.write_index(index, str(_index_path(store_dir)))
    _meta_path(store_dir).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _CACHE.pop(str(_store_dir(store_dir)), None)


def upsert_chunks(
    chunks: list[DocChunk],
    vectors: list[list[float]],
    store_dir: str | Path | None = None,
) -> int:
    """
    Add all chunks to the FAISS index and persist metadata.

    Notes:
      - This implementation appends; ingestion uses reset=True to rebuild cleanly.
      - vectors must be the same length/order as chunks.
      - The index dimension is taken from the vectors, so any embedding model works.
    """
    if not chunks:
        return 0
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must have the same length")

    vec_np = np.asarray(vectors, dtype=np.float32)
    if vec_np.ndim != 2:
        raise ValueError(f"Expected a 2-D array of vectors, got {vec_np.shape}")

    loaded = _load(store_dir)
    if loaded:
        index, meta = loaded.index, list(loaded.meta)
        if vec_np.shape[1] != index.d:
            raise ValueError(f"Expected vectors of dim {index.d}, got {vec_np.shape[1]}")
    else:
        index, meta = faiss.IndexFlatIP(vec_np.shape[1]), []

    before = index.ntotal
    index.add(vec_np)

    # Store payload per vector row. Keep only what's needed for RAG + citations.
    for c in chunks:
        meta.append(
            {
                "domain": c.domain,
                "source": c.source,
                "text": c.text,
                "act": c.act,
                "section": c.section,
            }
        )

    _save(index, meta, store_dir)

    added = int(index.ntotal - before)
    logger.info(f"FAISS upsert complete: added={added}, total={index.ntotal}")
    return added


def _hit(meta: list[dict[str, Any]], idx: int, score: float) -> dict[str, Any]:
    payload = meta[idx] if 0 <= idx < len(meta) else {}
    return {
        "id": idx,
        "score": float(score),
        "domain": payload.get("domain", "Unknown"),
        "source": payload.get("source", "Unknown"),
        "text": payload.get("text", ""),
        "act": payload.get("act", ""),
        "section": payload.get("section", ""),
    }


def search_similar(
    query_vector: list[float],
    top_k: int,
    store_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """
    Search the FAISS index and return top_k chunks with payload + score.
    """
    loaded = _load(store_dir)
    if loaded is None or loaded.index.ntotal == 0:
        return []

    q = np.asarray([query_vector], dtype=np.float32)
    if q.shape[1] != loaded.index.d:
        raise ValueError(f"Expected query_vector dim {loaded.index.d}, got {q.shape[1]}")

    # Over-fetch so that excluded (Bill-commentary) chunks do not shrink the result.
    k = min(loaded.index.ntotal, top_k + 64)
    scores, ids = loaded.index.search(q, k)
    return [
        _hit(loaded.meta, idx, score)
        for score, idx in zip(scores[0].tolist(), ids[0].tolist())
        if idx != -1 and not loaded.meta[idx].get("excluded")
    ][:top_k]


def search_bm25(
    query: str,
    top_k: int,
    store_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Lexical BM25 search over the stored chunk texts."""
    loaded = _load(store_dir)
    if loaded is None or not loaded.meta:
        return []
    if loaded.bm25 is None:
        loaded.bm25 = BM25Okapi(
            [_TOKEN.findall(m.get("text", "").lower()) for m in loaded.meta]
        )
    tokens = _TOKEN.findall(query.lower())
    if not tokens:
        return []
    scores = loaded.bm25.get_scores(tokens)
    for i, m in enumerate(loaded.meta):
        if m.get("excluded"):
            scores[i] = 0.0
    order = np.argsort(-scores)[:top_k]
    return [_hit(loaded.meta, int(i), scores[i]) for i in order if scores[i] > 0]


def search_hybrid(
    query: str,
    query_vector: list[float],
    top_k: int,
    store_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """
    Reciprocal rank fusion of dense and BM25 rankings (E3).

    score(d) = sum over rankers of 1 / (rrf_k + rank(d)). A query written in another
    language than the corpus gets no BM25 hits, so the fusion degrades to dense search.
    """
    pool = settings.hybrid_pool
    dense = search_similar(query_vector, pool, store_dir)
    lexical = search_bm25(query, pool, store_dir)

    fused: dict[int, dict[str, Any]] = {}
    for ranking in (dense, lexical):
        for rank, hit in enumerate(ranking, start=1):
            entry = fused.setdefault(hit["id"], dict(hit, score=0.0))
            entry["score"] += 1.0 / (settings.rrf_k + rank)
    return sorted(fused.values(), key=lambda h: h["score"], reverse=True)[:top_k]


def section_hits(
    pairs: list[tuple[str, str]],
    store_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """First chunk of each (act, section) pair, in the given order (missing ones skipped)."""
    loaded = _load(store_dir)
    if loaded is None or not pairs:
        return []
    out: list[dict[str, Any]] = []
    for act, sec in pairs:
        for idx, m in enumerate(loaded.meta):
            if m.get("act") == act and m.get("section") == sec and not m.get("excluded"):
                out.append(_hit(loaded.meta, idx, 0.0))
                break
    return out


def search_hybrid_in_acts(
    query: str,
    query_vector: list[float],
    acts: set[str],
    top_k: int,
    store_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Hybrid search restricted to the sections of the given Acts (act routing)."""
    loaded = _load(store_dir)
    if loaded is None or loaded.index.ntotal == 0:
        return []
    n = loaded.index.ntotal
    dense = [h for h in search_similar(query_vector, n, store_dir) if h["act"] in acts]
    lexical = [h for h in search_bm25(query, n, store_dir) if h["act"] in acts]
    fused: dict[int, dict[str, Any]] = {}
    for ranking in (dense, lexical):
        for rank, hit in enumerate(ranking, start=1):
            entry = fused.setdefault(hit["id"], dict(hit, score=0.0))
            entry["score"] += 1.0 / (settings.rrf_k + rank)
    return sorted(fused.values(), key=lambda h: h["score"], reverse=True)[:top_k]
