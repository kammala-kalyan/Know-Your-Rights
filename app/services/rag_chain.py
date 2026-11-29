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
from app.services.vector_store import (
    search_bm25,
    search_hybrid,
    search_hybrid_in_acts,
    search_similar,
    section_hits,
)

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
- Never cite a section that is not in the context. Do not cite section numbers from memory:
  if a point has no matching context header, write it without a citation.
- Use only the provisions that apply to the user's facts. Do not describe sub-sections for
  situations the user did not mention (for example dismissal or resignation when the user is
  still employed, or discrimination when none is described).
- Answer the user's exact facts: if a provision makes the other side's action unlawful, or
  sets a limit, deadline, compensation or penalty that applies, say so plainly.
- Under "What You Can Do" and "Important Notes", write short points, each on its own line
  starting with "- ".
- Under "What You Can Do", give these steps in order: (1) the evidence to keep, (2) ONLY for
  money, property or service disputes: send a written demand to the other side with a date to
  comply, (3) where to file: the authority, Magistrate, police or complaint the context
  provides, with its citation, (4) free legal aid from the District Legal Services Authority
  (national helpline 15100).
- Never advise contacting an abuser or attacker. If the user faces violence or threats, the
  first step is: in immediate danger call 112 (police); women can also call 181.
- Only when the user is owed unpaid salary, wages, a deposit, a refund or other dues, add
  under "Important Notes": do not sign any "full and final settlement" or waiver until paid.
- Do not mention the short title, commencement date or the territories an Act extends to.
- Do not leave the answer empty.
- If the context does not cover the problem at all, answer only: Information not found in
  legal documents. Never put that sentence inside an answer that gives information.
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


_CITE_GROUP = re.compile(r"\[([^\[\]]{1,160})\]")
_CITE_ITEM = re.compile(r"(?:\b([A-Z]{2,6})\s*)?s\.\s*(\d{1,3}[A-Z]{0,2})\b")


def extract_citations(answer: str) -> list[tuple[str, str]]:
    seen: list[tuple[str, str]] = []
    for act, sec in _CITATION.findall(answer):
        if (act, sec) not in seen:
            seen.append((act, sec))
    # Grouped citations such as "[DVA s.18, s.19, s.21]": later items inherit the Act.
    for group in _CITE_GROUP.findall(answer):
        act = None
        for m in _CITE_ITEM.finditer(group):
            act = m.group(1) or act
            if act and (act, m.group(2)) not in seen:
                seen.append((act, m.group(2)))
    return seen


_VIOLENCE = re.compile(
    r"\b(beat|beats|beating|hit|hits|abus\w*|assault\w*|violen\w*|threat\w*|harass\w*|rape|molest\w*|"
    r"stalk\w*|attack\w*|kill|murder|dowry|cruelty|torture\w*|slap\w*)\b", re.IGNORECASE)
_MONEY_OWED = re.compile(
    r"\b(salary|salaries|wage|wages|deposit|advance|refund|dues|unpaid|not paid|bonus|gratuity|"
    r"payment|owe|owes|owed|money)\b", re.IGNORECASE)
_REPEALED = re.compile(r"\b(Indian Penal Code|Code of Criminal Procedure|IPC|CrPC|Cr\.P\.C)\b")
_BAD_CITATION = re.compile(r"\s*\[[A-Z]{2,6}\s*s\.\s*[a-z]{1,3}\]")
_SAFETY_STEP = "- If you are in immediate danger, call 112 (police). Women can also call 181 (women's helpline)."


def _guard_answer(answer: str, question: str, acts: list[str]) -> str:
    """
    Deterministic fixes for rules a 7B model does not reliably follow. Runs on every answer:
    no "written demand" to an abuser, the settlement warning only for money owed, no repealed
    IPC/CrPC, no malformed citations, the emergency numbers first for violence, no repeats.
    """
    violence = bool(_VIOLENCE.search(question)) or bool(acts and acts[0] in {"DVA", "POCSO", "POSH", "SCST", "PCRA"})
    money = bool(_MONEY_OWED.search(question))
    out: list[str] = []
    seen: set[str] = set()
    for line in answer.splitlines():
        low = line.lower()
        if violence and "written demand" in low:
            continue
        if not money and "full and final" in low:
            continue
        if _REPEALED.search(line) and "repealed" not in low:
            continue
        line = _BAD_CITATION.sub("", line)
        key = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().lower()
        if len(key) > 30 and key in seen:
            continue
        seen.add(key)
        out.append(line)
    if violence and "112" not in "\n".join(out):
        for i, line in enumerate(out):
            if re.match(r"\s*\**\s*what you can do", line, re.IGNORECASE):
                out.insert(i + 1, _SAFETY_STEP)
                break
    elif violence:
        # Already mentioned, but make it the first step.
        idx = next((i for i, l in enumerate(out) if re.match(r"\s*\**\s*what you can do", l, re.IGNORECASE)), None)
        pos = next((i for i, l in enumerate(out) if "112" in l), None)
        if idx is not None and pos is not None and pos > idx + 1:
            out.insert(idx + 1, out.pop(pos))
    # Renumber "1." style lists inside each section after lines were removed or moved.
    n = 0
    for i, line in enumerate(out):
        m = re.match(r"(\s*)\d+([.)])\s+(.*)", line)
        if m:
            n += 1
            out[i] = f"{m.group(1)}{n}{m.group(2)} {m.group(3)}"
        elif line.strip().endswith(":") or not line.strip():
            n = 0
    return "\n".join(out)


def _drop_stray_refusal(answer: str) -> str:
    """Remove the refusal sentence when the model put it inside an informative answer."""
    lines = answer.splitlines()
    kept = [l for l in lines if ABSTAIN_MESSAGE.rstrip(".").lower() not in l.lower()]
    informative = sum(1 for l in kept if len(l.strip()) > 40)
    return "\n".join(kept) if informative >= 3 and len(kept) < len(lines) else answer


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


# Casual English ("hasn't", "I'm") scores lower with the reranker than the written-out form
# the abstention threshold was calibrated on, so expand contractions before retrieval.
_CONTRACTIONS = [
    (r"\bwon't\b", "will not"), (r"\bcan't\b", "cannot"), (r"\bshan't\b", "shall not"),
    (r"\b(\w+)n't\b", r"\1 not"), (r"\bi'm\b", "I am"), (r"\b(\w+)'re\b", r"\1 are"),
    (r"\b(\w+)'ve\b", r"\1 have"), (r"\b(\w+)'ll\b", r"\1 will"), (r"\b(\w+)'d\b", r"\1 would"),
]


# Act routing: the LLM picks the governing Acts from this list (code: what it covers).
_ACTS = {
    "BNS": "Bharatiya Nyaya Sanhita 2023 - crimes and punishments: theft, snatching, robbery, cheating, assault, murder, dowry death, cruelty, defamation, stalking",
    "BNSS": "Bharatiya Nagarik Suraksha Sanhita 2023 - criminal procedure: FIR, arrest, bail, police investigation, complaint to magistrate",
    "BSA": "Bharatiya Sakshya Adhiniyam 2023 - evidence in court",
    "CONST": "Constitution of India - fundamental rights, equality, freedom, writs",
    "COW": "Code on Wages 2019 - salary/wages not paid or delayed, minimum wages, deductions from wages, bonus, equal pay",
    "COSS": "Code on Social Security 2020 - provident fund, ESI, gratuity, maternity benefit, compensation for workplace injury",
    "IRC": "Industrial Relations Code 2020 - layoff, retrenchment, termination of workers, strikes, trade unions, standing orders",
    "POSH": "Sexual Harassment of Women at Workplace Act - workplace sexual harassment, internal complaints committee",
    "CPA": "Consumer Protection Act 2019 - defective product, deficient service, refund, consumer complaint",
    "DPDP": "Digital Personal Data Protection Act 2023 - misuse or sharing of personal data, consent",
    "ITA": "Information Technology Act 2000 - cyber crime, hacking, online fraud, obscene content online, identity theft",
    "DVA": "Protection of Women from Domestic Violence Act 2005 - abuse by husband or family, protection order, right to residence",
    "HMA": "Hindu Marriage Act 1955 - Hindu marriage, divorce, maintenance, child custody",
    "SMA": "Special Marriage Act 1954 - inter-religion or court marriage, its divorce",
    "HSA": "Hindu Succession Act 1956 - inheritance, share of daughters and sons in family property",
    "ICA": "Indian Contract Act 1872 - agreements, breach of contract, compensation for breach",
    "TPA": "Transfer of Property Act 1882 - sale, mortgage, lease, gift of property",
    "KRA": "Karnataka Rent Act 1999 - landlord and tenant in Karnataka/Bengaluru: rent, eviction, essential supplies",
    "MTA": "Model Tenancy Act 2021 - rent agreement, security deposit refund, eviction, landlord and tenant duties",
    "RERA": "Real Estate (Regulation and Development) Act 2016 - builder delay in flat possession, homebuyer refund",
    "NIA": "Negotiable Instruments Act 1881 - cheque bounce / dishonour",
    "MVA": "Motor Vehicles Act 1988 - driving licence, traffic offences, road accident compensation, insurance",
    "MWPSC": "Maintenance and Welfare of Parents and Senior Citizens Act 2007 - children not caring for elderly parents",
    "POCSO": "Protection of Children from Sexual Offences Act 2012 - sexual offences against children",
    "SCST": "Scheduled Castes and Scheduled Tribes (Prevention of Atrocities) Act - caste atrocities",
    "PCRA": "Protection of Civil Rights Act 1955 - untouchability",
    "RTI": "Right to Information Act 2005 - asking government offices for information",
    "LSAA": "Legal Services Authorities Act 1987 - free legal aid, Lok Adalat",
}

_ROUTE_PROMPT = (
    "You classify a person's legal problem under Indian law. From the list below, choose the "
    "one or two Acts that most directly govern the problem. Reply only with their codes "
    "separated by a comma, for example: COW, IRC. If none of the Acts covers the problem, "
    "reply NONE.\n\nACTS:\n" + "\n".join(f"{k}: {v}" for k, v in _ACTS.items())
)


async def _route_acts(question: str) -> tuple[list[str], bool]:
    """Return (Act codes in order of preference, at most two; True if the LLM said NONE)."""
    try:
        reply = await chat_complete(
            [{"role": "system", "content": _ROUTE_PROMPT}, {"role": "user", "content": question}],
            temperature=0.0, max_tokens=12)
    except Exception as exc:  # routing only helps ranking; never block an answer
        logger.warning("Act routing failed (%s)", exc)
        return [], False
    if reply.strip().upper().startswith("NONE"):
        logger.info("Act routing: %r -> NONE", reply.strip())
        return [], True
    codes: list[str] = []
    for c in re.findall(r"[A-Z]{2,6}", reply.upper()):
        if c in _ACTS and c not in codes:
            codes.append(c)
    logger.info("Act routing: %r -> %s", reply.strip(), codes[:2])
    return codes[:2], False


# Where a citizen applies or complains under each Act, checked against the section text in
# the index. Criminal Acts point to the FIR provision of the BNSS.
_REMEDY_SECTIONS: dict[str, list[tuple[str, str]]] = {
    "COW": [("COW", "45")],
    "IRC": [("IRC", "53")],
    "RERA": [("RERA", "31")],
    "CPA": [("CPA", "35")],
    "DVA": [("DVA", "12"), ("BNS", "85")],
    "NIA": [("NIA", "138"), ("NIA", "142")],
    "MWPSC": [("MWPSC", "5")],
    "BNS": [("BNSS", "173")],
    "BNSS": [("BNSS", "173")],
    "ITA": [("BNSS", "173")],
    "POSH": [("POSH", "9")],
    "POCSO": [("POCSO", "19")],
    "RTI": [("RTI", "6")],
    "LSAA": [("LSAA", "12")],
    "MTA": [("MTA", "30")],
    "DPDP": [("DPDP", "13")],
    "MVA": [("MVA", "166")],
    "ICA": [("ICA", "73")],
    "PCRA": [("PCRA", "15")],
}
_MAX_PASSAGES = 6  # keeps prompt + answer inside Ollama's 4096-token context


async def _retrieve_in_acts(text: str, acts: set[str], cfg: RagConfig) -> list[dict[str, Any]]:
    vec = await embed_single(text, cfg.embedding_model, cfg.query_prefix)
    return search_hybrid_in_acts(text, vec, acts, cfg.retrieve_k, cfg.store_dir)


def normalize_question(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'")
    for pattern, repl in _CONTRACTIONS:
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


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
    asked = question  # shown back to the user unchanged
    question = normalize_question(question)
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
    routed = False
    routing_said_none = False
    routed_acts: list[str] = []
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
            acts: list[str] = []
            if settings.act_routing:
                t = time.perf_counter()
                acts, said_none = await _route_acts(base_q)
                routed_acts = acts
                timings["act_routing"] = time.perf_counter() - t
                if acts:
                    pool += await _retrieve_in_acts(base_q, set(acts), cfg)
                    pool += await _retrieve_in_acts(rewritten, set(acts), cfg)
            union = list({h["id"]: h for h in pool}.values())
            t = time.perf_counter()
            if acts:
                # Rank everything, then prefer sections of the routed Acts: the small reranker
                # matches surface words, so "salary for two months" otherwise ranks injury
                # compensation formulas above "wages shall be paid by the seventh day".
                # The first-choice Act gets the full boost, the second half of it.
                ranked = await rerank(rewritten, union, len(union), cfg.reranker_model)
                boost = {a: settings.act_routing_boost / (i + 1) for i, a in enumerate(acts)}
                ranked.sort(key=lambda h: -(h["rerank_score"] + boost.get(h.get("act"), 0.0)))
                # "Short title, extent and commencement" (s.1) never helps a citizen and invites
                # off-topic notes ("extends to the whole of India except ...").
                ranked = [h for h in ranked if h.get("section") != "1"] or ranked
                # People need to know where to go, and the remedy section (application to the
                # Magistrate, claims authority, complaint) rarely shares words with the problem,
                # so the ranker misses it. Add the first-choice Act's remedy sections from a
                # fixed, verified list, keeping the context to MAX_PASSAGES passages.
                remedy = [h for h in section_hits(_REMEDY_SECTIONS.get(acts[0], []))
                          if h["id"] not in {r["id"] for r in ranked[: cfg.final_k]}]
                if remedy:
                    remedy = await rerank(rewritten, remedy, len(remedy), cfg.reranker_model)
                keep = max(cfg.final_k - len(remedy), 3)
                hits = ranked[:keep] + remedy
                hits = hits[:_MAX_PASSAGES]
            else:
                hits = await rerank(rewritten, union, cfg.final_k, cfg.reranker_model)
            gate_hits = await rerank(base_q, [dict(h) for h in hits], len(hits), cfg.reranker_model)
            timings["rerank"] = time.perf_counter() - t
            if acts:
                timings["routed_acts"] = len(acts)
                routed = True
            elif settings.act_routing and said_none:
                routing_said_none = True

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
        # Calibrated gate: the plain question's best score (as evaluated in the paper).
        below = threshold is not None and _best_score(gate_hits if gate_hits is not None else hits) < threshold
        if routed:
            # The LLM named a governing Act from the corpus: that judgement replaces both the
            # score cutoff (lay wording under-scores) and the relevance check.
            below = False
        elif routing_said_none:
            below = True
        if not below and not routed and settings.relevance_check and hits:
            # A section can mention the question's words without being about it (the Code on
            # Wages mentions "income-tax" when computing bonus), so the LLM confirms relevance.
            t = time.perf_counter()
            below = not await _is_relevant(question_en or question, hits)
            timings["relevance_check"] = time.perf_counter() - t
        if below:
            localized = _abstain_messages().get(lang[0]) if lang else None
            return QueryResponse(
                question=asked,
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

    answer = _drop_stray_refusal(answer)
    answer = _guard_answer(answer, question_en or question, routed_acts)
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
        question=asked,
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
