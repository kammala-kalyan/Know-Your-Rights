# Mistakes to avoid

Each problem below was found while testing real questions. For each one: what went wrong,
why it happened, what now stops it, and how to check it. Code references are in
`app/services/`.

## A. Retrieval: the system finds the wrong law

| # | Mistake | Why it happened | What prevents it now | Check |
|---|---------|-----------------|----------------------|-------|
| A1 | Lay wording is refused or gets the wrong sections ("salary not paid" got Social Security injury-compensation sections) | The small reranker matches surface words, not meaning, and the score cutoff was tuned on cleanly written questions | **Act routing**: the LLM first picks the governing Act(s) from the 27; their sections are searched separately and boosted (`ACT_ROUTING=true`, `_route_acts`) | "my employer hasn't paid my salary for 2 months" → COW s.17 |
| A2 | "hasn't", "I'm", "won't" lower the score enough to cause a refusal | The cutoff was calibrated on written-out English | Contractions are expanded before retrieval (`normalize_question`) | Same question with and without "hasn't" gives the same sources |
| A3 | Citing text that is not law ("COW s.69 (r): limitation raised to three years") | Gazette PDFs append the Bill's *Statement of Objects and Reasons*; the parser filed it under the last section number | The parser cuts at the **last** such heading in the second half of the text (`statute_chunker.py`); index rebuilt as `faiss_db_app_v4` | No chunk contains "Clause N of the Bill" or "Statement of Objects" |
| A4 | Cutting at the *first* heading would delete most of an Act (Karnataka Rent Act: 72 → 12 chunks) | Some state Acts quote an amending Act's statement near the start | Only the last heading, and only past the halfway point | Dry run: every Act keeps all its sections |
| A5 | The answer never says *where to go* (no s.45 claim, no DVA s.12 application) | Remedy sections share no words with the problem, so the ranker never picks them | Fixed, verified list `_REMEDY_SECTIONS`: each Act's application, complaint or claim section is always added | DV question → DVA s.12 in sources; wages → COW s.45 |
| A6 | "Short title, extent and commencement" (s.1) is retrieved and the answer says "extends to India except J&K" (outdated since 2019) | Long questions match the Act's opening words | s.1 is removed from the passages; the prompt forbids extent and commencement notes | DV answer has no J&K line |
| A7 | Telugu, Kannada and other questions are refused although the Act is in the corpus | Translation failed silently: `.env` pointed to moved folders (`D:/tools/it2env`) | Paths fixed (`D:/D/tools/it2env`, `D:/D/hf_cache/hub`). **After moving folders, update `TRANSLATION_PYTHON` and `TRANSLATION_CACHE_DIR`** | Log shows no "English pivot unavailable" warning |

## B. Generation: the 7B model ignores instructions

The model does not reliably follow prompt rules, so every rule that matters for safety is
also enforced in code (`_guard_answer`, `_drop_stray_refusal`), whatever the model writes.

| # | Mistake | What prevents it now |
|---|---------|----------------------|
| B1 | Telling a domestic-violence victim to "send a written demand to your husband" | Code removes "written demand" lines whenever the question involves violence, abuse or harassment, or the Act is DVA, POCSO, POSH, SC/ST or PCRA |
| B2 | Missing emergency help for violence cases | Code puts "call 112 (police); women 181" **first** under What You Can Do |
| B3 | "Do not sign a full and final settlement" in a case with no money owed | Code keeps that line only when the question is about salary, wages, a deposit, a refund or dues |
| B4 | Mentioning the repealed IPC or CrPC | Code removes such lines (they were replaced by BNS and BNSS on 1 July 2024) |
| B5 | Garbage citations such as "[DVA s.h]" | Code strips them |
| B6 | "Information not found in legal documents" printed inside a real answer | Code removes it when the answer has content |
| B7 | The same sentence repeated in two sections | Code drops exact repeats |
| B8 | **Section numbers cited from memory** (DVA s.18–22 were not retrieved; "monetary relief s.22" is wrong, it is s.20) | Cannot be prevented with a 7B model. It is **detected**: the citation check now reads grouped citations ("[DVA s.18, s.19]") and the answer page shows a yellow **"Please verify"** note listing them |

## C. Interface

| # | Mistake | What prevents it now |
|---|---------|----------------------|
| C1 | A refusal still listed "Sources", which looked contradictory | On a refusal the page hides sources and notes and shows free legal aid |
| C2 | Sources shown as "data" | Sources are shown as "ACT s.N (file)" |
| C3 | All five headings crammed into one box | The answer is split into its five sections |

## D. Demo day

1. **Restart the laptop.** Do not open Oracle, MySQL, SQL Server, Epic Games, Discord, Telegram or the ChatGPT app. The system needs about 12 GB of free RAM; with less, Windows swaps and one answer can take 30+ minutes or time out.
2. Start Ollama, then the backend, then the frontend. Ask **one English warm-up question** before the panel arrives.
3. **One question at a time.** Never run tests or a second query in parallel.
4. Indian-language questions take 3–6 minutes. Use one, last, and warn the panel.
5. **Rollback** if anything misbehaves: set `ACT_ROUTING=false` and `FAISS_DIR=app/data/faiss_db_app_v3` in `.env`, then restart the backend. That is the system evaluated in the paper.

## E. What is still not guaranteed

- A 7B model on a laptop will sometimes summarise loosely or miss a point that is in the
  context (e.g. the 50% deduction cap in COW s.18). The guards remove *unsafe* output and the
  citation check flags *unverified* citations, but they cannot make the model complete.
- The remedy list covers 19 Acts. A new Act added to `app/data/` needs its remedy section
  added to `_REMEDY_SECTIONS`, checked against the Act text.
- This is legal information, not legal advice. Every answer points to free legal aid (15100).
