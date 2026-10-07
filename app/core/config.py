import re

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Equivalent to legacy `class Config: env_file = ".env"` (Pydantic v2 / pydantic-settings)
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Qdrant
    qdrant_url: str = ""
    qdrant_api: str = ""
    qdrant_collection: str = "legal_docs"

    # OpenRouter
    openrouter_key: str = ""

    # Groq
    groq_api: str = ""
    groq_llm_model: str = "openai/gpt-oss-120b"

    # LLM provider: "groq" or "openrouter"
    llm_provider: str = "groq"

    # Models (resolved from OpenRouter — used for embeddings only)
    embedding_model: str = ""
    llm_model: str = ""

    # Embedding dimensions for the chosen model
    # nvidia/llama-nemotron-embed-vl-1b-v2 outputs 2048-dim vectors
    embedding_dim: int = 384  # all-MiniLM-L6-v2 outputs 384-dim vectors

    # RAG config
    top_k: int = 5

    # ------------------------------------------------------------------
    # Local / Offline RAG settings
    # ------------------------------------------------------------------

    # Local embeddings (sentence-transformers)
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Local re-ranker (cross-encoder)
    local_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 5
    retrieve_top_k: int = 20

    # Local vector store (FAISS) persistence
    faiss_dir: str = "app/data/faiss_db"

    # ------------------------------------------------------------------
    # OCR settings
    # ------------------------------------------------------------------

    # IndicOCR device: "cpu" for CPU, "cuda" for NVIDIA GPU
    ocr_device: str = "cpu"

    # Minimum extracted text length before OCR fallback is triggered
    ocr_min_text_length: int = 50

    # Local LLM via Ollama
    # Never use "localhost" in stored value — avoids IPv4/IPv6 mismatches
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "mistral"

    @field_validator("ollama_url", mode="before")
    @classmethod
    def _normalize_ollama_url(cls, v: object) -> str:
        if v is None or (isinstance(v, str) and not v.strip()):
            return "http://127.0.0.1:11434"

        s = str(v).strip().rstrip("/")
        s = re.sub(r"(?i)localhost", "127.0.0.1", s)

        return s


settings = Settings()