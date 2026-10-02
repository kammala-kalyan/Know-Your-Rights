"""
rag_chain.py
------------
RAG pipeline:
  1. Embed the user's question (via OpenRouter embeddings)
  2. Retrieve top-k relevant chunks from Qdrant
  3. Build a structured system prompt with the retrieved context
  4. Call the LLM via the unified llm_client (Groq or OpenRouter)
  5. Return the answer and the source chunks used
"""

from app.models.schemas import QueryResponse, SourceChunk
from app.services.embeddings import embed_single
from app.services.llm_client import chat_complete
from app.services.reranker import rerank
from app.services.vector_store import search_similar
from app.core.config import settings


_SYSTEM_PROMPT = """
You are an Indian Legal Awareness Assistant.

Read the legal context and answer the user's situation.

You MUST answer in this format:

Situation Identified:
Relevant Laws:
Legal Information:
What You Can Do:
Important Notes:

Rules:
- Use only the provided context.
- Use simple language.
- Do not leave the answer empty.
- If not found, say: Information not found in legal documents.

LEGAL CONTEXT:
{context}
"""


async def answer_query(
    question: str,
    top_k: int | None = None,
) -> QueryResponse:
    """
    Full RAG pipeline: question → context retrieval → LLM answer.

    Args:
        question: User's natural language legal question.
        top_k:    How many context chunks to retrieve (falls back to config).

    Returns:
        QueryResponse with answer text and source chunks.
    """
    # 1. Embed the question
    query_vector = await embed_single(question)

    # 2. Retrieve similar chunks from local FAISS
    # Retrieve more than final top_k and then rerank for better precision.
    initial_k = settings.retrieve_top_k
    results = search_similar(query_vector, top_k=initial_k)

    # 3. Re-rank with cross-encoder (offline)
    final_k = top_k or settings.rerank_top_n
    reranked = await rerank(question, results, top_n=final_k)

    # 4. Build context block from retrieved chunks
    context_parts: list[str] = []
    source_chunks: list[SourceChunk] = []

    for hit in reranked:
        domain = hit.get("domain", "Unknown")
        source = hit.get("source", "Unknown")
        text = hit.get("text", "")
        score = round(float(hit.get("score", 0.0)), 4)
        rerank_score = hit.get("rerank_score", None)
        if rerank_score is not None:
            rerank_score = round(float(rerank_score), 4)
 
        context_parts.append(f"[{domain} | {source}]\n{text}")
        source_chunks.append(
            SourceChunk(
                domain=domain,
                source=source,
                text=text,
                score=score,
                rerank_score=rerank_score,
            )
        )

    context_block = "\n\n---\n\n".join(context_parts)

    # 5. Call local LLM via Ollama
    messages = [
        {
            "role": "system",
            "content": _SYSTEM_PROMPT.format(context=context_block),
        },
        {
            "role": "user",
            "content": question,
        },
    ]
    answer = await chat_complete(messages, temperature=0.2, max_tokens=1024)

    return QueryResponse(
        question=question,
        answer=answer,
        sources=source_chunks,
    )
