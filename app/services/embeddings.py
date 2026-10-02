"""
embeddings.py
-------------
Local (offline) embeddings using sentence-transformers.

Embedding model:
  sentence-transformers/all-MiniLM-L6-v2

This replaces the cloud OpenRouter embeddings, enabling fully offline operation
after the model is downloaded once.
"""

from __future__ import annotations

import asyncio
from typing import Optional

from sentence_transformers import SentenceTransformer

from app.core.config import settings

_model: Optional[SentenceTransformer] = None


def _get_model() -> SentenceTransformer:
    """
    Lazy-load the local embedding model.

    First run may download weights (requires internet once).
    Subsequent runs work offline.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.local_embedding_model)
    return _model


def _embed_sync(texts: list[str]) -> list[list[float]]:
    model = _get_model()
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a batch of texts and return float vectors (async wrapper).
    """
    if not texts:
        return []
    return await asyncio.to_thread(_embed_sync, texts)


async def embed_single(text: str) -> list[float]:
    """Convenience wrapper for embedding a single string."""
    vectors = await embed_texts([text])
    return vectors[0]
