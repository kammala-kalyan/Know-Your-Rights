"""
embeddings.py
-------------
Local (offline) embeddings using sentence-transformers.

Default embedding model:
  sentence-transformers/all-MiniLM-L6-v2

The model can be overridden per call (E1: multilingual models such as BAAI/bge-m3 or
intfloat/multilingual-e5-base). Models are cached by name.
"""

from __future__ import annotations

import asyncio

from sentence_transformers import SentenceTransformer

from app.core.config import settings

_models: dict[str, SentenceTransformer] = {}


def _get_model(name: str | None = None) -> SentenceTransformer:
    """
    Lazy-load a local embedding model.

    First run may download weights (requires internet once).
    Subsequent runs work offline.
    """
    name = name or settings.local_embedding_model
    if name not in _models:
        model = SentenceTransformer(name, device=settings.retrieval_device)
        # BGE-M3 defaults to 8192 tokens; chunks are at most ~500 words, so cap memory use.
        model.max_seq_length = min(model.max_seq_length or 512, 1024)
        _models[name] = model
    return _models[name]


def _embed_sync(texts: list[str], model_name: str | None, prefix: str) -> list[list[float]]:
    model = _get_model(model_name)
    vectors = model.encode(
        [prefix + t for t in texts],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


async def embed_texts(
    texts: list[str],
    model_name: str | None = None,
    prefix: str | None = None,
) -> list[list[float]]:
    """
    Embed a batch of passages and return float vectors (async wrapper).
    """
    if not texts:
        return []
    prefix = settings.embedding_passage_prefix if prefix is None else prefix
    return await asyncio.to_thread(_embed_sync, texts, model_name, prefix)


async def embed_single(
    text: str,
    model_name: str | None = None,
    prefix: str | None = None,
) -> list[float]:
    """Embed one query string (uses the query prefix unless one is given)."""
    prefix = settings.embedding_query_prefix if prefix is None else prefix
    vectors = await embed_texts([text], model_name, prefix)
    return vectors[0]
