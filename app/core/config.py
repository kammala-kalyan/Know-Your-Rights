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
    # Device for the embedding model and reranker. CPU keeps GPU and RAM free for the
    # LLM and OCR (CUDA initialisation alone reserves several GB on Windows).
    retrieval_device: str = "cpu"
    rerank_top_n: int = 5
    retrieve_top_k: int = 20

    # Local vector store (FAISS) persistence
    faiss_dir: str = "app/data/faiss_db"

    # ------------------------------------------------------------------
    # Paper enhancements (E1-E4). Defaults reproduce the original pipeline.
    # ------------------------------------------------------------------

    # E2: "window" (500-word windows) or "statute" (one chunk per section)
    chunking_mode: str = "window"

    # E1: embedding prefixes (multilingual-e5 needs "query: " / "passage: ")
    embedding_query_prefix: str = ""
    embedding_passage_prefix: str = ""

    # E3: "dense" or "hybrid" (dense + BM25 fused with reciprocal rank fusion)
    retrieval_mode: str = "dense"
    rrf_k: int = 60
    hybrid_pool: int = 50

    # E4: abstain when the best rerank score is below this value (None = never).
    # Must be calibrated on a development split; scale depends on the reranker.
    abstain_threshold: float | None = None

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
    # Ollama defaults to a short context window that silently truncates long legal context.
    ollama_num_ctx: int = 4096

    # Indian-language answers: generate in English, then translate with IndicTrans2.
    translate_answers: bool = True
    translation_model: str = "ai4bharat/indictrans2-en-indic-dist-200M"
    translation_model_to_english: str = "ai4bharat/indictrans2-indic-en-dist-200M"
    # Translate Indian-language questions to English for retrieval, the abstention gate
    # (threshold calibrated on English) and the LLM. Falls back silently if unavailable.
    english_pivot: bool = True
    # Let the LLM rewrite the question in statutory terms before retrieval (deployed app).
    query_rewrite: bool = True
    # Let the LLM confirm the retrieved provisions govern the question before answering.
    relevance_check: bool = True
    # Let the LLM pick the 1-2 Acts that govern the question; their sections are searched
    # separately and preferred in the ranking (fixes lay wording such as "salary not paid").
    act_routing: bool = False
    act_routing_boost: float = 3.0
    # Hide the Bill's "Statement of Objects and Reasons" / "Notes on Clauses" that gazette
    # PDFs append after the last section (the parser labels it as that section).
    exclude_bill_commentary: bool = False
    translation_cache_dir: str = ""  # empty = default Hugging Face cache
    # Python of the separate environment that runs IndicTrans2 (needs transformers 4.x)
    translation_python: str = "python"
    # Seconds to wait for a local answer; Indian-language answers on a laptop can take minutes.
    ollama_timeout: float = 600.0

    @field_validator("ollama_url", mode="before")
    @classmethod
    def _normalize_ollama_url(cls, v: object) -> str:
        if v is None or (isinstance(v, str) and not v.strip()):
            return "http://127.0.0.1:11434"

        s = str(v).strip().rstrip("/")
        s = re.sub(r"(?i)localhost", "127.0.0.1", s)

        return s


settings = Settings()