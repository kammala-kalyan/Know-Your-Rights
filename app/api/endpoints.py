"""
endpoints.py
------------
FastAPI routers for the Legal Awareness System.

Routes:
  POST /api/v1/ingest  — Extract, chunk, embed, and store the PDF
  POST /api/v1/query   — Answer a legal question via RAG
  GET  /api/v1/health  — Health check
"""

import logging
from pathlib import Path
from fastapi import APIRouter, HTTPException, status

from app.models.schemas import IngestResponse, QueryRequest, QueryResponse
from app.services.embeddings import embed_texts
from app.services.document_loader import load_data_dir_chunks
from app.services.rag_chain import answer_query
from app.services.vector_store import ensure_store, upsert_chunks

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1")

def _resolve_data_dir() -> Path:
    """
    Resolve the dataset directory regardless of where uvicorn is launched from.
    Prefers ./data if present; otherwise falls back to ./app/data.
    """
    candidates = [Path("data"), Path("app/data")]
    for c in candidates:
        if c.exists() and c.is_dir():
            return c
    return candidates[-1]


_DATA_DIR = _resolve_data_dir()


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@router.get("/health", tags=["System"])
async def health() -> dict:
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Ingest endpoint
# ---------------------------------------------------------------------------

@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    tags=["Ingestion"],
    summary="Extract, embed, and store legal document chunks locally (FAISS)",
)
async def ingest() -> IngestResponse:
    """
    Recursively processes files under the data directory:
      - Supported: .pdf, .txt, .md
      - Metadata per chunk: domain (parent folder), source (file name)

    1. Loads all files and splits them into chunks.
    2. Generates local embeddings (sentence-transformers).
    3. Upserts vectors + metadata into local FAISS.

    Call this once (or whenever the PDF is updated).
    """
    if not _DATA_DIR.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Data directory not found at {_DATA_DIR.resolve()}",
        )

    # Step 1: Load + chunk all supported files
    logger.info(f"Loading documents from data dir: {_DATA_DIR.resolve()} …")
    chunks = load_data_dir_chunks(_DATA_DIR)
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No chunks could be extracted from the data directory.",
        )
    logger.info(f"Extracted {len(chunks)} chunks.")

    # Step 2: Reset local FAISS store (rebuild index + metadata)
    ensure_store(reset=True)

    # Step 3: Embed in batches and upsert
    texts = [c.text for c in chunks]
    batch_size = 64  # Local embeddings; keep reasonable for RAM/CPU
    all_vectors: list[list[float]] = []


    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        logger.info(f"Embedding batch {i // batch_size + 1}/{-(-len(texts) // batch_size)}")
        vectors = await embed_texts(batch)
        all_vectors.extend(vectors)

    # Step 4: Upsert into FAISS
    count = upsert_chunks(chunks, all_vectors)
    logger.info(f"Upserted {count} vectors into FAISS.")

    return IngestResponse(
        message="Ingestion complete.",
        chunks_ingested=count,
    )


# ---------------------------------------------------------------------------
# Query endpoint
# ---------------------------------------------------------------------------

@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    tags=["Query"],
    summary="Answer a legal question using RAG over stored legal documents",
)
async def query(request: QueryRequest) -> QueryResponse:
    """
    Retrieves semantically relevant legal context and answers the question
    strictly based on the retrieved text. No legal advice is provided.
    """
    if not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question must not be empty.",
        )

    try:
        response = await answer_query(
            question=request.question,
            top_k=request.top_k,
        )
    except Exception as exc:
        logger.exception("Error in RAG pipeline")
        err_msg = str(exc).strip() or repr(exc) or exc.__class__.__name__
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG pipeline error: {err_msg}",
        ) from exc

    return response
