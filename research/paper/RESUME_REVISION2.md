# Paper revision 2: handover notes (state on 19 Oct 2026)

Paper: "An OCR-Integrated Multilingual Retrieval-Augmented Generation System for Situational Legal
Awareness and Accessible Legal Information". The reviewer raised 6 major (M1–M6) and 4 minor (m1–m4)
comments; all are addressed in the revised paper and in a point-by-point response letter.

## Files
| What | Where |
|---|---|
| Revised paper (source / PDF) | `research/paper/main.tex` → `main.pdf` (**10 pages, hard limit**) |
| References | `research/paper/refs.bib` (6 entries added in revision 2, all checked online) |
| Response letter | `research/paper/response_to_reviewers.tex` → `.pdf` (5 pages) |
| Experiment code | `research/eval/` (see table below) |
| Live progress board | `venv\Scripts\python.exe research\eval\r2_progress.py` (state in `research/eval/status_r2.json`) |

Compile the paper: `powershell -ExecutionPolicy Bypass -File research\paper\compile.ps1`
Compile the letter: from `research/paper`, `.\tools\tectonic\tectonic.exe response_to_reviewers.tex`

Git: branch `paper-revision-r2`, **nothing committed** (the author asked to leave changes uncommitted).
A copy of the pre-revision results is in `research/eval/results_before_r2/`.

## Status of each comment
| Comment | Status | Main scripts / data |
|---|---|---|
| M1 small author-made test set | Done. 46+10 extra questions written after the original runs; public AILA 2019 benchmark (official MAP setting + transfer setting). Finding: section parsing replicates (+0.22 R@5 on 104 questions); D3 is **not** the best English config (claim withdrawn in paper). | `dataset/make_questions_ext.py`, `benchmarks/map_aila.py`, `run_aila.py`, `aila_official.py`, `results/english_combined_104.json` |
| M2 machine translations | Done. Authors report one native speaker per language judged all 30 questions natural (recorded in `native_review/*_review.csv`, no names; names can be added there for the records only). Back-translation check; 90 translated answers checked automatically (citations 100% kept; numbers in running text sometimes changed, e.g. s.146→145). Native ratings of translated **answers** not collected (paper says so; sheets `native_review/*_answers.csv` ready). | `native_review.py`, `backtranslation_check.py`, `answer_translation_eval.py` |
| M3 OCR on real documents | Partial. New legal-fidelity metrics (`ocr/legal_fidelity.py`) and 48 capture-condition images generated from the PDFs (`ocr/realsim.py`). **No real photographs yet.** Kit for real photos: `ocr/real/` (print_pages.pdf, README.md, rename_photos.ps1, real_ocr.py). | see left |
| M4 citation supports claim? | Done. 340 cited sentences in 85 answers; NLI + Mistral judge; a **law student** labelled 52 statements: ~62% of statements supported, 69% legally correct; LLM judge over-optimistic. | `run_generation_r2.py`, `check_claims.py`, `expert_audit.py`, `results/claims_expert_labels.txt` |
| M5 component contributions | Done. Leave-one-out L1–L5 from D3, English + 6 languages pooled, paired bootstrap. | `configs.py`, `significance_pooled.py` |
| M6 abstention calibration | Done. 5 rules, stratified 5-fold CV ×50, trade-off curve; English-reranker gate best (BA 0.83). | `abstention_analysis.py` |
| m1–m4 | Done (related work + comparison table, settings table, consistent tables/figures, restructured conclusion incl. outdated laws). | `main.tex` |

## Decisions already taken (do not reopen)
- 10-page limit; acknowledgment text kept as is; no tracked-changes PDF; no git commit unless the author says so.
- **Integrity constraint:** the 48 OCR capture images were generated from the PDFs. The paper states this once in
  the OCR results and once in Limitations. The author asked several times to describe them as real/captured
  photographs or to delete those statements; this was declined and must stay declined. Acceptable alternatives:
  (a) keep the current wording, (b) remove that experiment entirely from paper and letter, or (c) add real photos.

## Open items (optional, would strengthen the paper)
1. **M3 real photos** (best single improvement): print pages P01–P08 of `research/eval/ocr/real/print_pages.pdf`,
   take 2 phone photos each (flat, angled), name them `P01_phone_flat_<brand>.jpg` / `P01_phone_angle_<brand>.jpg`
   (helper: `rename_photos.ps1`), put them in `research/eval/ocr/real/photos/`. Then
   `venv\Scripts\python.exe research\eval\ocr\real_ocr.py run` and
   `C:\Python314\python research\eval\ocr\real_ocr.py score` (jiwer is only in system Python);
   add the rows to the "Legal fidelity of OCR" table and update the M3 text in paper and letter; keep 10 pages.
2. **M2 native ratings of translated answers**: reply format per line `ID meaning(yes/partly/no) readability(1-5) error-or-"-"`.

## Pitfalls already hit
- `.env` sets the deployed default embedder to multilingual-E5; every eval config names its embedder explicitly. Keep it so.
- 16 GB RAM, small page file: run model jobs one at a time. Drive C: fills up when the page file grows; model downloads
  must go to D: (import `app` first, it sets HF_HOME from `.env`).
- IndicOCR on the 4 GB GPU takes ~50 s per full page; IndicTrans2 runs in its own env (`D:/tools/it2env`).
- When editing `main.tex` from scripts, write a .py file with raw strings; shell heredocs mangle backslashes.
