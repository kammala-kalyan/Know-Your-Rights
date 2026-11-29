"""
rag_chain.py
------------
RAG pipeline:
  1. Embed the user's question (local sentence-transformers model)
  2. Retrieve candidates from the local FAISS index (dense, or dense + BM25 hybrid)
  3. Re-rank the candidates with a local cross-encoder
  4. Abstain if the best evidence is too weak (optional, E4)
  5. Build a structured prompt and call the configured LLM (Groq, OpenRouter or Ollama)
  6. Check that every citation in the answer points to a retrieved section (E4)

``RagConfig`` selects the variant, so the same code serves the deployed system and
every configuration in the ablation study.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import logging

from app.core.config import settings
from app.models.schemas import QueryResponse, SourceChunk
from app.services.embeddings import embed_single
from app.services.llm_client import chat_complete
from app.services.reranker import rerank
from app.services.vector_store import search_bm25, search_hybrid, search_similar

logger = logging.getLogger(__name__)


@dataclass
class RagConfig:
    store_dir: str | None = None
    embedding_model: str | None = None
    query_prefix: str | None = None
    retrieval_mode: str = field(default_factory=lambda: settings.retrieval_mode)
    use_retrieval: bool = True
    use_rerank: bool = True
    reranker_model: str | None = None
    retrieve_k: int = field(default_factory=lambda: settings.retrieve_top_k)
    final_k: int = field(default_factory=lambda: settings.rerank_top_n)
    abstain_threshold: float | None = field(default_factory=lambda: settings.abstain_threshold)
    temperature: float = 0.2
    max_tokens: int = 1024


ABSTAIN_MESSAGE = "Information not found in legal documents."

_REWRITE_PROMPT = (
    "Rewrite the user's problem as a short search query for Indian statutes, using the legal terms "
    "a statute would use (for example 'security deposit', 'wages', 'tenant', 'landlord', 'employer'). "
    "Output only the query, at most 25 words."
)

_SYSTEM_PROMPT = """
You are an Indian Legal Awareness Assistant.

Read the legal context and answer the user's situation.
Write the answer in the same language as the user's question. Keep the five headings
below in English.

You MUST answer in this format:

Situation Identified:
Relevant Laws:
Legal Information:
What You Can Do:
Important Notes:

Rules:
- Use only the provided context.
- Use simple language.
- Every legal statement must carry a citation in the form [ACT s.NUMBER], for example
  [BNS s.303], copied from the headers of the context passages you used.
- Never cite a section that is not in the context.
- Do not leave the answer empty.
- If not found, say: Information not found in legal documents.
- The Indian Penal Code (IPC) and the Code of Criminal Procedure (CrPC) were repealed on
  1 July 2024. Never mention them. Name each Act exactly as its citation header says:
  BNS = Bharatiya Nyaya Sanhita, 2023; BNSS = Bharatiya Nagarik Suraksha Sanhita, 2023.

LEGAL CONTEXT:
{context}
"""

_NO_CONTEXT_PROMPT = """
You are an Indian Legal Awareness Assistant.

Answer the user's situation from your own knowledge.
Write the answer in the same language as the user's question. Keep the five headings
below in English.

You MUST answer in this format:

Situation Identified:
Relevant Laws:
Legal Information:
What You Can Do:
Important Notes:

Rules:
- Use simple language.
- Cite the laws you rely on in the form [ACT s.NUMBER], for example [BNS s.303].
- Do not leave the answer empty.
"""

_CITATION = re.compile(r"\b([A-Z]{2,6})\s*s\.\s*(\d{1,3}[A-Z]{0,2})\b")


# Unicode blocks of the scripts the system supports. Devanagari is shared by Hindi and
# Marathi; Marathi is recognised by the letter "ळ" and common Marathi-only words.
_SCRIPTS = (
    ("ऀ", "ॿ", "Hindi", "Devanagari"),
    ("ঀ", "৿", "Bengali", "Bengali"),
    ("஀", "௿", "Tamil", "Tamil"),
    ("ఀ", "౿", "Telugu", "Telugu"),
    ("ಀ", "೿", "Kannada", "Kannada"),
)
_MARATHI_HINTS = ("ळ", "आहे", "काय", "मला", "माझ", "कसे", "केल्यास", "नाही", "च्या", "ने ", "ला ")
_HINDI_HINTS = ("है", "हैं", "क्या", "मुझे", "मेरे", "मेरी", "के लिए", "में", "नहीं", "की ", "को ")


def detect_language(text: str) -> tuple[str, str] | None:
    """Return (language, script) for Indian-language text, or None for English/Latin."""
    counts = {}
    for ch in text:
        for lo, hi, lang, script in _SCRIPTS:
            if lo <= ch <= hi:
                counts[(lang, script)] = counts.get((lang, script), 0) + 1
    if not counts:
        return None
    lang, script = max(counts, key=counts.get)
    if lang == "Hindi":
        mr = sum(text.count(h) for h in _MARATHI_HINTS)
        hi = sum(text.count(h) for h in _HINDI_HINTS)
        if mr > hi:
            lang = "Marathi"
    return lang, script


def extract_citations(answer: str) -> list[tuple[str, str]]:
    seen: list[tuple[str, str]] = []
    for act, sec in _CITATION.findall(answer):
        if (act, sec) not in seen:
            seen.append((act, sec))
    return seen


async def retrieve(
    question: str, cfg: RagConfig, timings: dict[str, float] | None = None
) -> list[dict[str, Any]]:
    """Embed -> search -> rerank. Returns the final context passages."""
    timings = timings if timings is not None else {}

    query_vector: list[float] = []
    t = time.perf_counter()
    if cfg.retrieval_mode != "bm25":
        query_vector = await embed_single(question, cfg.embedding_model, cfg.query_prefix)
    timings["embed"] = time.perf_counter() - t

    t = time.perf_counter()
    if cfg.retrieval_mode == "bm25":
        results = search_bm25(question, cfg.retrieve_k, cfg.store_dir)
    elif cfg.retrieval_mode == "hybrid":
        results = search_hybrid(question, query_vector, cfg.retrieve_k, cfg.store_dir)
    else:
        results = search_similar(query_vector, cfg.retrieve_k, cfg.store_dir)
    timings["search"] = time.perf_counter() - t

    t = time.perf_counter()
    if cfg.use_rerank:
        results = await rerank(question, results, cfg.final_k, cfg.reranker_model)
    else:
        results = results[: cfg.final_k]
    timings["rerank"] = time.perf_counter() - t
    return results


_ABSTAIN_FILE = Path(__file__).resolve().parents[1] / "data" / "abstain_messages.json"


@lru_cache(maxsize=1)
def _abstain_messages() -> dict[str, str]:
    """Abstention message per language, translated once with IndicTrans2."""
    try:
        return json.loads(_ABSTAIN_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


_RELEVANCE_PROMPT = (
    "You check legal search results. Answer YES if at least one of the provisions below "
    "deals with the subject of the user's problem (even partly), and NO only if all of them "
    "are about unrelated matters. Answer with one word.\n\n"
    "PROVISIONS:\n{context}"
)


async def _is_relevant(question: str, hits: list[dict[str, Any]]) -> bool:
    context = "\n\n".join(f"[{h.get('act') or h.get('source')} s.{h.get('section') or '-'}] "
                          f"{h.get('text', '')[:500]}" for h in hits[:5])
    try:
        verdict = await chat_complete(
            [{"role": "system", "content": _RELEVANCE_PROMPT.format(context=context)},
             {"role": "user", "content": question}],
            temperature=0.0, max_tokens=3)
    except Exception as exc:  # never block an answer because the check failed
        logger.warning("Relevance check failed (%s); answering", exc)
        return True
    return not verdict.strip().upper().startswith("NO")


def _best_score(hits: list[dict[str, Any]]) -> float:
    if not hits:
        return float("-inf")
    top = hits[0]
    return float(top.get("rerank_score", top.get("score", 0.0)))


async def answer_query(
    question: str,
    top_k: int | None = None,
    cfg: RagConfig | None = None,
) -> QueryResponse:
    """
    Full RAG pipeline: question -> context retrieval -> LLM answer.

    Args:
        question: User's natural language legal question.
        top_k:    How many context chunks to retrieve (falls back to config).
        cfg:      Pipeline variant; defaults to the settings-driven deployment.

    Returns:
        QueryResponse with answer text, source chunks, citation check and timings.
    """
    cfg = cfg or RagConfig()
    if top_k:
        cfg.final_k = top_k
    timings: dict[str, float] = {}

    hits: list[dict[str, Any]] = []
    lang = detect_language(question)
    question_en: str | None = None
    if cfg.use_retrieval and lang and settings.english_pivot:
        # English pivot: the abstention threshold was calibrated on English questions and
        # did not transfer to Indian languages, so translate the question first.
        from app.services.translator import translate_to_english

        t = time.perf_counter()
        try:
            question_en = await translate_to_english(question, lang[0])
        except Exception as exc:  # model not downloaded / worker problem: keep native path
            logger.warning("English pivot unavailable (%s); using the original question", exc)
        timings["translate_question"] = time.perf_counter() - t

    gate_hits: list[dict[str, Any]] | None = None
    if cfg.use_retrieval and settings.query_rewrite and (question_en or not lang):
        # Lay wording ("advance", "salary not paid") rarely matches statutory wording
        # ("security deposit", "wages shall be paid"), so the LLM rewrites the question in
        # legal terms. The rewrite only orders the evidence; the abstention gate below still
        # scores the plain question, on which the threshold was calibrated.
        base_q = question_en or question
        t = time.perf_counter()
        try:
            rewritten = (await chat_complete(
                [{"role": "system", "content": _REWRITE_PROMPT}, {"role": "user", "content": base_q}],
                temperature=0.0, max_tokens=60)).strip().strip('"')
        except Exception as exc:
            logger.warning("Query rewrite failed (%s); using the original question", exc)
            rewritten = ""
        timings["rewrite"] = time.perf_counter() - t
        if rewritten:
            cand_cfg = replace(cfg, use_rerank=False, final_k=cfg.retrieve_k)
            pool = await retrieve(base_q, cand_cfg, timings)
            if question_en:
                pool += await retrieve(question, cand_cfg, {})
            pool += await retrieve(rewritten, cand_cfg, {})
            union = list({h["id"]: h for h in pool}.values())
            t = time.perf_counter()
            hits = await rerank(rewritten, union, cfg.final_k, cfg.reranker_model)
            gate_hits = await rerank(base_q, [dict(h) for h in hits], len(hits), cfg.reranker_model)
            timings["rerank"] = time.perf_counter() - t

    if cfg.use_retrieval and gate_hits is None:
        if question_en:
            # Candidates from both the original and the English question (BM25 only matches
            # the English one), reranked against the English question.
            cand_cfg = replace(cfg, use_rerank=False, final_k=cfg.retrieve_k)
            native = await retrieve(question, cand_cfg, timings)
            english = await retrieve(question_en, cand_cfg, {})
            union = list({h["id"]: h for h in native + english}.values())
            t = time.perf_counter()
            hits = await rerank(question_en, union, cfg.final_k, cfg.reranker_model)
            timings["rerank"] = time.perf_counter() - t
        else:
            hits = await retrieve(question, cfg, timings)

    if cfg.use_retrieval:
        threshold = cfg.abstain_threshold
        below = threshold is not None and _best_score(gate_hits if gate_hits is not None else hits) < threshold
        if not below and settings.relevance_check and hits:
            # A section can mention the question's words without being about it (the Code on
            # Wages mentions "income-tax" when computing bonus), so the LLM confirms relevance.
            t = time.perf_counter()
            below = not await _is_relevant(question_en or question, hits)
            timings["relevance_check"] = time.perf_counter() - t
        if below:
            localized = _abstain_messages().get(lang[0]) if lang else None
            return QueryResponse(
                question=question,
                question_english=question_en,
                answer=localized or ABSTAIN_MESSAGE,
                answer_original=ABSTAIN_MESSAGE if localized else None,
                language=lang[0] if lang else "English",
                sources=_to_sources(hits),
                abstained=True,
                timings=timings,
            )

    if cfg.use_retrieval:
        context_block = "\n\n---\n\n".join(_format_hit(h) for h in hits)
        system = _SYSTEM_PROMPT.format(context=context_block)
    else:
        system = _NO_CONTEXT_PROMPT

    # The LLM understands English far better than Indian languages, so give it the
    # English question when the pivot translation is available.
    user_content = question_en or question
    max_tokens = cfg.max_tokens
    translate = bool(lang) and settings.translate_answers
    if translate:
        # The 7B model writes poor Indian-language text (repetition, wrong facts), so it
        # answers in English and IndicTrans2 translates the answer afterwards.
        system += "\nLANGUAGE: Write the answer in English.\n"
    elif lang:
        name, script = lang
        system += (
            f"\nLANGUAGE: The user wrote in {name}. Write every sentence of your answer in "
            f"{name} using the {script} script. Keep the five headings in English and keep "
            f"citations such as [BNS s.303] exactly as written.\n"
        )
        user_content = f"{question}\n\n(Answer in {name}.)"
        max_tokens = int(max_tokens * 1.5)  # Indic scripts need more tokens per word

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    t = time.perf_counter()
    answer = await chat_complete(
        messages, temperature=cfg.temperature, max_tokens=max_tokens
    )
    timings["generate"] = time.perf_counter() - t

    # Citations are checked on the English text; translation keeps them unchanged.
    cited = extract_citations(answer)
    available = {(h.get("act", ""), h.get("section", "")) for h in hits}
    invalid = [f"{a} s.{s}" for a, s in cited if (a, s) not in available]

    answer_original = None
    if translate:
        from app.services.translator import translate_answer

        t = time.perf_counter()
        try:
            answer_original = answer
            answer = await translate_answer(answer, lang[0])
        except Exception:
            logger.exception("Translation failed; returning the English answer")
            answer, answer_original = answer_original, None
        timings["translate"] = time.perf_counter() - t

    return QueryResponse(
        question=question,
        question_english=question_en,
        answer=answer,
        answer_original=answer_original,
        language=lang[0] if lang else "English",
        sources=_to_sources(hits),
        citations=[f"{a} s.{s}" for a, s in cited],
        invalid_citations=invalid,
        abstained=False,
        timings=timings,
    )


def _format_hit(hit: dict[str, Any]) -> str:
    if hit.get("act") and hit.get("section"):
        label = f"{hit['act']} s.{hit['section']} | {hit.get('source', 'Unknown')}"
    else:
        label = f"{hit.get('domain', 'Unknown')} | {hit.get('source', 'Unknown')}"
    return f"[{label}]\n{hit.get('text', '')}"


def _to_sources(hits: list[dict[str, Any]]) -> list[SourceChunk]:
    out = []
    for hit in hits:
        rerank_score = hit.get("rerank_score")
        out.append(
            SourceChunk(
                domain=hit.get("domain", "Unknown"),
                source=hit.get("source", "Unknown"),
                text=hit.get("text", ""),
                score=round(float(hit.get("score", 0.0)), 4),
                rerank_score=None if rerank_score is None else round(float(rerank_score), 4),
                act=hit.get("act") or None,
                section=hit.get("section") or None,
            )
        )
    return out
