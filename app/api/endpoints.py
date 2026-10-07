"""
endpoints.py
------------
FastAPI routers for the Legal Awareness System.

Routes:
  POST /api/v1/ingest  — Extract, chunk, embed, and store the PDF
  POST /api/v1/upload  — Upload a PDF, OCR if needed, and add it to FAISS
  POST /api/v1/query   — Answer a legal question via RAG
  GET  /api/v1/health  — Health check
"""

import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status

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

        logger.info(
            f"Embedding batch "
            f"{i // batch_size + 1}/{-(-len(texts) // batch_size)}"
        )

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
# User document upload endpoint
# ---------------------------------------------------------------------------

@router.post(
    "/upload",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    tags=["Ingestion"],
    summary="Upload a legal PDF, extract text, OCR if needed, and add it to FAISS",
)
async def upload_document(
    file: UploadFile = File(...),
) -> IngestResponse:
    """
    Upload a legal PDF and add its extracted content to the existing
    FAISS knowledge base.

    Processing flow:
      1. Receive the uploaded PDF.
      2. Save it temporarily.
      3. Use the existing document loader.
      4. PyMuPDF extracts normal PDF text.
      5. IndicOCR is automatically used if the PDF contains little/no text.
      6. Existing chunking is applied.
      7. Generate embeddings.
      8. Append the new chunks to the existing FAISS store.

    The uploaded PDF is not permanently stored in app/data.
    """

    # -----------------------------------------------------------------------
    # Step 1: Validate the uploaded file
    # -----------------------------------------------------------------------

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file name provided.",
        )

    safe_filename = Path(file.filename).name

    allowed_extensions = {
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".png",
    ".jpg",
    ".jpeg",
    }
    file_extension = Path(safe_filename).suffix.lower()

    if file_extension not in allowed_extensions:
        raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Supported file types: PDF, DOCX, TXT, MD, PNG, JPG, and JPEG.",
    )

    # -----------------------------------------------------------------------
    # Step 2: Read the uploaded file
    # -----------------------------------------------------------------------

    file_contents = await file.read()

    if not file_contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded PDF is empty.",
        )

    try:
        # -------------------------------------------------------------------
        # Step 3: Create a temporary directory for this upload
        #
        # The folder is named "user_upload" so the existing document loader
        # automatically assigns:
        #
        # domain = "user_upload"
        #
        # and:
        #
        # source = uploaded PDF filename
        #
        # This also ensures that only the current uploaded file is processed.
        # -------------------------------------------------------------------

        with tempfile.TemporaryDirectory() as temp_dir:

            upload_dir = Path(temp_dir) / "user_upload"
            upload_dir.mkdir(parents=True, exist_ok=True)

            file_path = upload_dir / safe_filename

            file_path.write_bytes(file_contents)

            logger.info(
                f"Processing uploaded document: {safe_filename}"
            )

            # ---------------------------------------------------------------
            # Step 4: Load and chunk the uploaded document
            #
            # This uses the SAME document loader as the existing ingestion
            # pipeline.
            #
            # Normal PDF:
            #     PyMuPDF extraction
            #
            # Scanned/image PDF:
            #     IndicOCR fallback
            # ---------------------------------------------------------------

            chunks = load_data_dir_chunks(upload_dir)

            if not chunks:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=(
                        "Could not extract usable text from the uploaded PDF."
                    ),
                )

            logger.info(
                f"Extracted {len(chunks)} chunks from uploaded document."
            )
            extracted_text = "\n\n".join(chunk.text for chunk in chunks)
            # ----------------------------------------------------------------
            # Step 5: Generate embeddings
            # ----------------------------------------------------------------

            texts = [chunk.text for chunk in chunks]

            batch_size = 64
            all_vectors: list[list[float]] = []

            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]

                logger.info(
                    f"Embedding upload batch "
                    f"{i // batch_size + 1}/{-(-len(texts) // batch_size)}"
                )

                vectors = await embed_texts(batch)
                all_vectors.extend(vectors)

            # ----------------------------------------------------------------
            # Step 6: Make sure the FAISS directory exists
            #
            # reset=False is important here.
            #
            # We DO NOT want to delete the existing legal-document index.
            # We only want to append the uploaded document's vectors.
            # ----------------------------------------------------------------

            ensure_store(reset=False)

            # ----------------------------------------------------------------
            # Step 7: Append uploaded document chunks to FAISS
            # ----------------------------------------------------------------

            count = upsert_chunks(chunks, all_vectors)

            logger.info(
                f"Uploaded document processed successfully: "
                f"{safe_filename}; chunks_added={count}"
            )

            # ----------------------------------------------------------------
            # Step 8: Return result to frontend
            # ----------------------------------------------------------------

            return IngestResponse(
                message=(
                    f"Document '{safe_filename}' uploaded and processed "
                    f"successfully."
                ),
                chunks_ingested=count,
                extracted_text=extracted_text,
            )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            f"Error processing uploaded document: {safe_filename}"
        )

        err_msg = str(exc).strip() or repr(exc) or exc.__class__.__name__

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document processing failed: {err_msg}",
        ) from exc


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