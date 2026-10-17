# Paper revision work packet

**Paper:** `research/paper/main.tex` (references in `research/paper/refs.bib`)
**Experiments:** `research/eval/` (commands in `research/README.md`)
**Prepared:** 17 Oct 2026

You are fixing the four items a reviewer raised. Work through the tasks **in order**, **one task at a time**, and commit after each one.

| Work package | What it is | Your time | Must do before submission? |
| --- | --- | --- | --- |
| WP1 | Replace outdated laws, fix 10 gold labels, rerun experiments, update numbers | 1.5–2 days + 3–5 h of laptop compute | Yes |
| WP2 | Expert review, native-speaker review, answer-correctness scoring | 1–3 days of work, 1–2 weeks waiting for reviewers | Recommended |
| WP3 | Make the main contribution clearer (writing) | 0.5–1 day | Yes |
| WP4 | Terminology and reference checks | 0.5 day | Yes |

**Minimum (WP1 + WP3 + WP4): 4–6 working days. Everything: 2–3 weeks elapsed.**

---

## 0. Read this first: rules for using an AI assistant (Copilot, Antigravity, Cursor, etc.)

Small coding models make confident mistakes on this kind of work: they rewrite whole files, "fix" numbers they were not asked to touch, invent section numbers and citations, and reformat LaTeX. Follow these rules and you will avoid that.

### 0.1 Rules for you

1. **One task per chat.** Start a fresh chat for each task below. Paste the AI rules block (0.2) first, then the task's prompt.
2. **Only open the files the task names.** Do not give the assistant the whole repo or "@workspace".
3. **Never accept a change you have not read.** Look at the diff (`git diff`) after every AI edit. If it touched lines outside the task, reject it: `git checkout -- <file>`.
4. **Humans decide every legal fact and every number.** Section numbers, penalty amounts and result values come from the Act text or from the result files, never from the assistant.
5. **Never let the assistant run the experiment scripts in "agent mode" unattended.** Run the commands yourself in a terminal and watch for errors.
6. **Commit after every task** with the commit message given. If something goes wrong you can go back one step.
7. Tasks marked **HUMAN** must not be given to an AI at all.

### 0.2 AI rules block (paste at the start of every chat)

```text
You are editing a research paper repository. Follow these rules strictly:
1. Change ONLY the exact lines or strings I give you. Do not reformat, reorder, re-indent or "improve" anything else.
2. Never invent numbers, section numbers, citations, author names, DOIs or results. If a value is missing, stop and ask me.
3. In LaTeX files keep every command exactly as written (\cite{...}, \ref{...}, \label{...}, \textbf{...}, math in $...$). Do not add packages.
4. Do not change any \cite key or any key in refs.bib.
5. Do not edit files under research/eval/results/ or research/eval/indexes/. They are produced by scripts.
6. Show me the full diff of every change before applying it.
7. If an instruction is ambiguous, ask a question instead of guessing.
```

### 0.3 Setup (HUMAN, 30 min)

```bash
cd KnowYourRights
git checkout main && git pull
git checkout -b paper-revision-2
# keep a copy of the current results so old and new numbers can be compared
cp -r research/eval/results research/eval/results_before_revision
```

- Free at least **5 GB** on the C: drive. During the last runs it had only about 250 MB free, which makes model downloads fail.
- Make sure Ollama is installed and `ollama list` shows `mistral`. It is needed for the generation step.

Commit: `chore: start paper revision branch`

---

## WP1. Correct the legal corpus and gold labels (do this first)

**Why:** the evaluated corpus contains the repealed Indian Evidence Act (IEA), 1872 and a Motor Vehicles Act (MVA) text from before the 2019 amendment. 10 of the 58 answerable questions are labelled with these texts, so their results measure retrieval of outdated law.

**Already in the repo:** `app/data/The Bharatiya Sakshya Adhiniyam, 2023.pdf` (the BSA, which replaced the IEA).
**Not in the repo:** the amended MVA text.

### Task 1.1: Download the amended Motor Vehicles Act (HUMAN, 30 min)

1. Go to India Code (https://www.indiacode.nic.in) and search "Motor Vehicles Act, 1988". Download the **current consolidated text** (it must include the Motor Vehicles (Amendment) Act, 2019).
2. Open it and check that section 185 mentions a fine of ten thousand rupees for a first offence. If it still says two thousand rupees, it is the old text: find another copy.
3. Move the old file **out of `app/data/`** (the gold-label script reads every PDF in `app/data/`, so a second MVA file there would confuse it):

```bash
mkdir -p ../old_corpus
mv "app/data/special_laws/THE MOTOR VEHICLES ACT.pdf" "../old_corpus/THE MOTOR VEHICLES ACT (pre-2019).pdf"
```

4. Save the new file as exactly `app/data/special_laws/THE MOTOR VEHICLES ACT.pdf` (same name as before).

Commit: `data: replace Motor Vehicles Act with amended 2019 text`

### Task 1.2: Swap the Evidence Act for the BSA in the evaluated corpus (AI allowed, 5 min)

File: `research/eval/dataset/evaluated_corpus.txt`

Prompt to paste:

```text
In research/eval/dataset/evaluated_corpus.txt, replace the line
THE INDIAN EVIDENCE ACT.pdf
with the line
The Bharatiya Sakshya Adhiniyam, 2023.pdf
Change nothing else in the file.
```

Check: `grep -n "EVIDENCE\|Sakshya" research/eval/dataset/evaluated_corpus.txt` must print only the Sakshya line.

> Optional: the file `THE PROTECTION OF CIVIL.pdf` in the list is a 2017 ministry report, not the Act. `app/data/Protection of Civil Rights Act, 1955.pdf` may be the real Act. If you open it and it is the Act, replace that line too. Otherwise leave it and keep the paper's note about it.

Commit: `data: evaluate on BSA instead of repealed Evidence Act`

### Task 1.3: Check the parser reads the new files (HUMAN, 15 min)

Run from the repository root:

```bash
python -c "
from pathlib import Path
from app.services.document_loader import read_file_text, act_code
from app.services.statute_chunker import _find_sections
for f in ['app/data/The Bharatiya Sakshya Adhiniyam, 2023.pdf', 'app/data/special_laws/THE MOTOR VEHICLES ACT.pdf']:
    s = _find_sections(read_file_text(Path(f)).replace(chr(13), chr(10)).split(chr(10)))
    print(act_code(Path(f).name), len(s), 'sections; has 23,26,63,118:', [k in s for k in ['23','26','63','118']], '; has 129,146,161,181,183,185:', [k in s for k in ['129','146','161','181','183','185']])
"
```

Expected: `BSA` with about 170 sections and `True` for 23, 26, 63 and 118; `MVA` with about 220 or more sections and `True` for all six MVA numbers. Write the two section counts down; they go into Table I of the paper.

If a section shows `False`, stop and tell the team. The parser may need a fix, which is not part of this packet.

### Task 1.4: Decide the new gold labels and key facts (HUMAN, 2–3 h)

Open each Act PDF, find the section and read it. **Do not ask an AI for section numbers or penalty amounts.**

| Question | Topic | Old label | Expected new label (confirm in the BSA PDF) |
| --- | --- | --- | --- |
| Q030 | Confession to police | IEA s.25 | BSA s.23 |
| Q031 | Electronic records (WhatsApp, printouts) | IEA s.65B | BSA s.63 |
| Q032 | Dying declaration | IEA s.32 | BSA s.26 |
| Q033 | Dowry death presumption | IEA s.113B | BSA s.118 |

For the six MVA questions the section numbers stay the same, but the key facts must come from the amended text. Fill in this table from the new PDF:

| Question | Topic | Label | Key fact to write (from the amended text) |
| --- | --- | --- | --- |
| Q043 | Drunk driving | MVA s.185 | First-offence punishment and fine amount: ____ |
| Q044 | Driving without a licence | MVA s.181 | Punishment and fine amount: ____ |
| Q045 | Helmet | MVA s.129 | Check the existing two facts still match: ____ |
| Q046 | Hit-and-run compensation | MVA s.161 | Check the existing facts still match (scheme section number may have changed): ____ |
| Q047 | Vehicle insurance | MVA s.146 | Check the existing fact still matches: ____ |
| Q048 | Speeding | MVA s.183 | Fine amounts by vehicle type: ____ |

Also check whether each key fact for Q030–Q033 still matches the BSA wording. Keep every key fact short, in the same style as the existing ones.

### Task 1.5: Edit the question file (AI allowed, 30 min)

File: `research/eval/dataset/make_questions_en.py` (the evidence questions are on lines 44–47 and the traffic questions on lines 57–62).

Give the assistant **one line at a time**. Prompt template:

```text
In research/eval/dataset/make_questions_en.py, find this exact line:
<paste the whole current line>
Replace it with this exact line:
<paste the whole new line you wrote>
Change nothing else. Keep the indentation and the trailing comma.
```

Example for Q030 (only if Task 1.4 confirmed BSA s.23 and the key fact):

```text
OLD:     ("evidence", "Can a confession made to a police officer be used against the accused in court?", [("IEA", "25")], ["no confession made to a police officer shall be proved against a person accused of any offence"]),
NEW:     ("evidence", "Can a confession made to a police officer be used against the accused in court?", [("BSA", "23")], ["no confession made to a police officer shall be proved against a person accused of any offence"]),
```

Rules: **do not change the question text** (the existing translations depend on it), and do not change any other question.

Then regenerate the data files (HUMAN, from the repository root):

```bash
python research/eval/dataset/make_questions_en.py
python research/eval/dataset/make_questions_multilingual.py
python research/eval/gold_texts.py
```

Check: the last command prints `missing: []`. If it lists anything, a label does not match the parsed text; go back to Task 1.4.

Check: `grep -c '"IEA"' research/eval/dataset/questions_en.jsonl` prints `0`.

Commit: `data: relabel evidence questions to BSA and traffic questions to amended MVA`

### Task 1.6: Rebuild the indexes (HUMAN, about 20 min, mostly waiting)

**Do not run `build_all_indexes.sh` or `run_bgem3_pipeline.sh` as they are.** The first also builds a BGE-M3 index that runs out of memory on the 16 GB laptop and is not used in the paper. The second builds the multilingual index from all of `app/data/` (now 27+ Acts) instead of the evaluated corpus. Run exactly these three commands from the repository root:

```bash
export PYTHONIOENCODING=utf-8
L=research/eval/dataset/evaluated_corpus.txt
python research/eval/build_index.py --files-list $L --out research/eval/indexes/window_minilm --chunking window
python research/eval/build_index.py --files-list $L --out research/eval/indexes/statute_minilm --chunking statute
python research/eval/build_index.py --files-list $L --out research/eval/indexes/statute_e5 --chunking statute --embedding intfloat/multilingual-e5-small --passage-prefix "passage: " --batch 16
```

The third takes about 15 minutes. Check that each `research/eval/indexes/*/build_info.json` has a new chunk count (the old count was 2126 for the two statute indexes and 1407 for the window index).

Indexes are not committed.

### Task 1.7: Rerun the experiments (HUMAN, 2–4 h, mostly waiting)

Run from the repository root, one command at a time, and check each finishes without an error:

```bash
python research/eval/run_retrieval.py --configs A0_original A1_no_rerank A2_bm25 B1_statute B2_statute_hybrid D1_m_dense D3_full --langs en
python research/eval/run_retrieval.py --configs A0_original D3_full --langs hi te ta kn bn mr
# significance.py APPENDS to its output file, so delete the old file first (a copy is in results_before_revision/)
rm research/eval/results/significance.jsonl
python research/eval/significance.py A0_original B1_statute
python research/eval/significance.py B1_statute B2_statute_hybrid
python research/eval/significance.py A1_no_rerank A0_original
python research/eval/significance.py A0_original D3_full
python research/eval/significance.py B1_statute D1_m_dense
python research/eval/significance.py B2_statute_hybrid D3_full
python research/eval/significance.py D3_full D3_full --lang hi
python research/eval/calibrate_abstention.py --config A0_original
python research/eval/calibrate_abstention.py --config B2_statute_hybrid
python research/eval/calibrate_abstention.py --config D3_full
python research/eval/run_pivot.py
python research/eval/run_generation2.py retrieve
python research/eval/run_generation2.py generate
python research/eval/summarize_generation.py D3_full
python research/eval/summarize_latency.py A0_original B2_statute_hybrid D3_full
python research/eval/make_tables.py > ../new_tables.txt
```

- Generation needs Ollama running with Mistral and takes about 30 minutes.
- The seven significance pairs are the ones in the old `significance.jsonl`. After the run, the new file must have exactly 7 lines: `wc -l research/eval/results/significance.jsonl`.

OCR (two of the twelve OCR test pages come from the MVA PDF, so the page results change). This needs the GPU and the project venv:

```bash
python research/eval/ocr/build_ocr_set.py
python research/eval/ocr/run_ocr.py
python research/eval/ocr/eval_ocr.py
```

Commit the new result files: `results: rerun all experiments on corrected corpus`

### Task 1.8: Put the new numbers into the paper (HUMAN decides values, AI may type them, 4–6 h)

This is the longest step. Every number in the abstract, Tables I–VII, Results, Discussion and Conclusion may change.

1. Compare old and new results: open each JSON file in `research/eval/results_before_revision/` next to the same file in `research/eval/results/`, and use `../new_tables.txt` for the new table rows.
2. Make a two-column list for yourself: old value, new value. Do it **from the result files**, never from memory or from an AI.
3. Find every place each old value appears:

```bash
grep -n "0\.534\|0\.724" research/paper/main.tex
```

   (repeat for each old value). Many values appear in two or three places (abstract, Results text, Conclusion).
4. Use the AI only to type replacements, one paragraph at a time:

```text
In research/paper/main.tex, in the paragraph that starts with "<first 8 words of the paragraph>",
replace these values and nothing else:
0.534 -> <new>
0.724 -> <new>
Do not rephrase any sentence.
```

5. If a result changes direction (for example, a difference is no longer significant, or B2 no longer declines all ten out-of-corpus questions), the **sentence** around it must change. Write that sentence yourself.

Text that must change because of WP1 (write these yourself):

- **Table I (corpus):** replace the row `Indian Evidence Act, 1872 (IEA)$^\dagger$` with the BSA and its new section and chunk counts from Task 1.3 and Task 1.6; update the MVA row and the Total. Delete the footnote text `$^\dagger$Repealed by the BSA, 2023.`
- **Implementation section:** the sentence starting `Three corpus defects surfaced during parsing` describes the defects you just fixed. Rewrite it to say the evaluated corpus uses the BSA and the amended MVA (keep the PCR sentence if you did not replace that file). Also update the sentence starting `After the evaluation, the deployed system was extended to 27 Acts`, which says the BSA replaces the repealed Evidence Act only in the deployed system.
- **Abstract:** "nine central Acts and the Constitution" stays correct only if the number of Acts did not change. Check it.
- **Discussion and Limitations:** delete the gold-label passage that starts `These defects also reach the gold labels:` and ends `a rebuilt index and rerun experiments.` It describes the problem you just fixed. Also update `\emph{Corpus currency:}` so it no longer says the corpus contains the repealed Evidence Act and an unamended MVA.

Final checks:

```bash
grep -n "IEA\|Evidence Act\|unamended" research/paper/main.tex
```

Every remaining match must be intentional (for example, the sentence explaining that the BSA replaced the Evidence Act).

Commit: `paper: update all results after corpus correction`

### WP1 done when

- [ ] `evaluated_corpus.txt` has no repealed or outdated Act
- [ ] All 10 labels and their key facts come from the current texts, checked by a human
- [ ] `gold_texts.py` prints `missing: []`
- [ ] Every file in `research/eval/results/` has been regenerated
- [ ] Every number in `main.tex` matches the new result files
- [ ] The Limitations section no longer describes outdated gold labels

---

## WP2. Strengthen the evaluation (recommended)

If you skip any part of WP2, **keep the current results and the current Limitations text**. It already states the sample sizes, that labels were not checked by a legal expert, that translations were not checked by native speakers, and that answers were not judged for correctness.

### Task 2.1: Expert review of gold labels (HUMAN, 2 h + waiting)

1. Export a spreadsheet with one row per answerable question: ID, question, gold section, section text (from `research/eval/dataset/questions_en.jsonl` and `gold_section_texts.json`). An AI may write this export script; check the row count is 58.
2. Send it to a lawyer or law faculty member. Ask them to mark each label **correct / wrong / incomplete** and to add any other section that also applies. About 3–4 h of their time.
3. Apply their corrections with Task 1.5's method, then rerun Task 1.6–1.8.
4. Add to the paper's Experimental Setup who reviewed the labels and what share they accepted unchanged.

### Task 2.2: Native-speaker review of translations (HUMAN, 2 h + waiting)

1. For each of the six languages, export the 30 translated questions next to the English ones.
2. Ask one native speaker per language to rate each as **natural / understandable but unnatural / wrong**, and to correct the wrong ones. About 1 h per person.
3. The translations are written inside `research/eval/dataset/make_questions_multilingual.py`. Replace each wrong translation there (one line at a time, as in Task 1.5), run that script again, rerun the multilingual retrieval and pivot commands from Task 1.7, and update Table III and the text.
4. Report in the paper how many translations were corrected per language.

### Task 2.3: Answer-correctness scoring (HUMAN, 1–2 days)

The current generation study only checks that a cited section was retrieved. Add a human judgement of correctness.

1. Use the 13 answers in `research/eval/results/generation_D3_full.jsonl`.
2. Two people score each answer independently on three questions, each 0 / 1 / 2: Is the legal statement correct? Does the cited section's text support it? Is the Act named correctly?
3. Report mean scores and agreement (Cohen's kappa) in the Answer Generation section, and update the Limitations sentence that starts `\emph{Answer quality:}`.

### Task 2.4: Larger test set (optional, 3–5 days)

Add questions to `make_questions_en.py` in the same format until there are about 150 answerable questions across the eight legal areas. New labels need Task 2.1 review; new questions need translating (`research/eval/translate_queries.py`) and Task 2.2 review. Then rerun Task 1.6–1.8. Only do this if there is time.

### For every result you report

Each number in the paper must state its sample size (n), and keep the 95% bootstrap intervals where the paper already shows them (Tables II and III).

---

## WP3. Make the research contribution clearer (writing, 0.5–1 day)

Do this after WP1, so the numbers are final. The main finding is that **section-aware parsing alone** raised Recall@5 from 0.534 to 0.724 (use the new WP1 values), while a better encoder and hybrid fusion added nothing significant in English.

**The Introduction has a fixed length of exactly 1,500 characters** as written in `main.tex` (the text between `\section{Introduction}` and the next `% ====` line, LaTeX commands such as `\cite{...}` included, spaces and punctuation included, line breaks not counted). **The Abstract has a fixed length of exactly 1,500 characters** (so it fits in the left column of page 1), counted the same way on the text inside `\textbf{...}` between `\begin{abstract}` and `\end{abstract}`. If you change a number in either, keep its length the same. The parser is already the first contribution. **Do not make the Introduction longer.** If you add words, remove the same number of characters. If WP1 changes 0.534 or 0.724, write the new values with three decimals so the count stays 1,500.

Write these yourself; an AI may help with wording, but check every claim:

1. **Literature Review, the paragraph starting `\textbf{Research gap.}`:** add two or three sentences on what existing legal RAG work does not evaluate. Allowed claims: none of the reviewed work evaluates statutes under the 2023 Indian codes, lay questions in Indian languages, or OCR input; the Indian legal NLP papers cited (Vats et al., IL-TUR, NyayGraph) do not compare retrieval units. **Before claiming a paper did not test something, read that paper's method section.**
2. **Proposed Methodology, E2 subsection:** one sentence on why statutes need their own parser (contents pages, comparison tables and footnotes break simple splitting).
3. **Results, English Retrieval Ablation:** one sentence tying the result back to the claim: the gain comes from the unit of retrieval, not the model.
4. **Abstract and Conclusion:** check both mention the parser result first among the findings.
5. Keep every claim limited to this corpus and test set ("in our experiments"). Do not generalise to legal RAG in general.

Commit: `paper: sharpen contribution and research gap`

---

## WP4. Terminology and references (0.5 day)

### Task 4.1: Confirm the terminology change (HUMAN, 15 min, already done)

"Citation verification" has already been replaced with "citation-reference check" throughout. Confirm:

```bash
grep -n -i "verif" research/paper/main.tex
```

The only matches should be "verifiable" (once, in the Literature Review about hallucination studies) and "expert-verified labels" (future work in the Conclusion). Also confirm the paper never says citations are "supported by" the retrieved context: `grep -n "supported by" research/paper/main.tex` should print nothing.

### Task 4.2: The three older references (HUMAN decision, 15 min)

`refs.bib` has 23 entries: 3 statutes, 17 papers from 2023–2025, and these 3 older papers:

| Key | Paper | Year | Why it is kept |
| --- | --- | --- | --- |
| `lewis2020rag` | Lewis et al., Retrieval-Augmented Generation | 2020 | Defines the method the system uses |
| `robertson2009bm25` | Robertson and Zaragoza, BM25 | 2009 | The system implements BM25 |
| `cormack2009rrf` | Cormack et al., Reciprocal Rank Fusion | 2009 | The RRF formula in the paper is theirs |

Recommendation: **keep all three.** Deleting them would mean citing someone else for these methods. If the supervisor insists on post-2022 only, add a recent paper next to each instead of deleting (for RAG, `fan2024ragsurvey` is already in the list). Do not let an AI pick replacement papers; it may invent them.

### Task 4.3: Check every citation supports its sentence (HUMAN, 2–3 h)

For each `\cite{...}` in `main.tex`, open the cited paper (not a summary, not an AI answer) and confirm the sentence is accurate. Most important:

- [ ] `dahl2024fictions`: at least 58% hallucination on verifiable U.S. case-law questions
- [ ] `magesh2025halluc`: 17–33% of queries wrong or misgrounded in commercial legal tools
- [ ] `chen2024densex`: propositions beat passages for retrieval and QA
- [ ] `chirkova2024mrag`: 13 languages; generators need prompting to answer in the user's language and code-switch
- [ ] `vats2023llmlsp`: good statute prediction; gender and religious bias
- [ ] `shukla2025nyaygraph`: graph context raises recall but lowers precision
- [ ] `wen2025abstention`: the paper says "most surveyed methods add model calls". This is our paraphrase; reword it if the survey does not support it
- [ ] `zhang2025ohrbench`: semantic noise hurts more than formatting noise
- [ ] `wiratunga2024cbrrag`: better answer quality on legal QA

### Task 4.4: Complete the bibliography entries (AI allowed for typing only, 1 h)

Look up each item yourself on the publisher page or ACL Anthology, then let the AI type it:

- [ ] Add page numbers for `wiratunga2024cbrrag` (ICCBR 2024, Springer LNCS), `zhang2025ohrbench` (ICCV 2025) and `chen2024m3` (Findings of ACL 2024)
- [ ] Replace "and others" with the full author list for `wiratunga2024cbrrag`, `vats2023llmlsp`, `zhang2025ohrbench` and `jiang2023mistral`
- [ ] Check whether `wang2024me5` and `jiang2023mistral` (arXiv only) have since appeared at a venue; if so, cite that version

Prompt template:

```text
In research/paper/refs.bib, in the entry with key <key>, set the field
pages = {<pages you looked up>},
Change nothing else in the file. Do not change the key.
```

Commit: `refs: complete bibliographic details`

---

## Final steps (HUMAN)

1. Compile the PDF: double-click `research/paper/compile.bat` (or run `powershell -ExecutionPolicy Bypass -File research\paper\compile.ps1`). It uses the bundled Tectonic compiler, runs BibTeX automatically and writes `research/paper/main.pdf`. The first run downloads the compiler and LaTeX packages (internet needed once). Overleaf also works: upload `main.tex`, `refs.bib` and `figs/`.
2. Check `research/paper/main.log` has no `undefined reference` or `Citation ... undefined` warnings. (Tectonic may print "TeX rerun seems needed, but stopping at 6 passes"; that is harmless as long as the PDF shows no `[?]` or `??`.)
3. `grep -n "PEND{" research/paper/main.tex` must show only the `\newcommand` line.
4. Check the Introduction still fits in the left column of page 1.
5. Read the whole PDF once, start to end.
6. Push the branch and open a pull request: `git push -u origin paper-revision-2`.

## File map

| File | What it holds | Task |
| --- | --- | --- |
| `research/paper/main.tex` | The paper | 1.8, 2.x, 3, 4.1, 4.3 |
| `research/paper/refs.bib` | References (23 entries) | 4.2, 4.4 |
| `research/eval/dataset/evaluated_corpus.txt` | Files in the evaluated corpus | 1.2 |
| `research/eval/dataset/make_questions_en.py` | English questions, gold labels, key facts | 1.5, 2.1, 2.4 |
| `research/eval/dataset/make_questions_multilingual.py` | Builds the 30-question parallel subset from the English file | 1.5 (run only) |
| `research/eval/gold_texts.py` | Builds `gold_section_texts.json` from every PDF in `app/data/` | 1.5 (run only) |
| `research/eval/build_index.py` | Builds one index | 1.6 |
| `research/eval/configs.py` | The evaluated configurations (A0 to D3) | do not edit |
| `research/eval/results/` | Every result the paper reports | 1.7 (regenerated by scripts) |
| `research/eval/make_tables.py` | Prints table rows from the results | 1.7, 1.8 |
| `research/eval/ocr/` | OCR test set and scripts (uses the MVA PDF) | 1.7 |
| `app/data/` | Source Act PDFs, including the BSA | 1.1 |
| `app/services/document_loader.py` | Maps file names to Act codes (BSA, MVA) | do not edit |
