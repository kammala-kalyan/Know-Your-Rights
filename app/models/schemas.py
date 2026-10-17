from pydantic import BaseModel, Field
from typing import Optional


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None  # overrides settings.top_k if provided


class SourceChunk(BaseModel):
    domain: Optional[str]
    source: Optional[str]
    text: str
    score: float
    rerank_score: Optional[float] = None
    act: Optional[str] = None
    section: Optional[str] = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceChunk]
    # English answer before translation (set only when the question was in another language)
    answer_original: Optional[str] = None
    language: Optional[str] = None
    # English translation of an Indian-language question (used for retrieval and the LLM)
    question_english: Optional[str] = None
    citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    abstained: bool = False
    timings: dict[str, float] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    message: str
    chunks_ingested: int
    extracted_text: Optional[str] = None
