# Submission checklist

## Must be zero before submitting
- [ ] `grep -c "PEND{" main.tex` returns 1 (only the macro definition) and `grep -c "%R_" main.tex` returns 0.
- [x] Author names, affiliations and e-mails filled in (order: Sarayu, Kalyan, Bhumika, Dr. U. Pavan Kumar).
- [ ] Guide confirms the author order and the acknowledgment wording.

## Evidence (each number in the paper traces to a file)
| Paper item | Source file |
|---|---|
| English ablation (Table V) | `eval/results/retrieval_summary.json` (`*__en`, key `all`) |
| p-values | `eval/results/significance.jsonl` |
| Multilingual retrieval (Table VI) | `eval/results/retrieval_summary.json` (`*__hi` ... `*__mr`) |
| Abstention (Table VII, cross-language sentence) | `eval/results/abstention_*.json`, `eval/results/retrieval/D3_full__*.jsonl` |
| Answer generation (Table VIII) | `eval/results/generation_summary_D3_full.json` |
| Latency (Table IX) | `eval/results/latency_summary.json` |
| OCR (Table X) | `eval/ocr/ocr_outputs.jsonl`, `eval/ocr/ocr_summary.json` |
| Corpus table | `eval/indexes/statute_minilm/meta.json` |

## Format
- [ ] Compile on Overleaf (`main.tex`, `refs.bib`), IEEEtran conference class.
- [ ] Check the target venue's page limit (currently 8 pages) and blind-review rule.
- [ ] Run IEEE PDF eXpress if the venue requires it.

## References
- [x] Only published sources in the reference list (peer-reviewed papers, one book, Gazette Acts).
- [x] Software without a published paper (Mistral 7B, multilingual-E5, mMARCO reranker, IndicOCR) credited in footnotes with links.
- [ ] Re-check page numbers on the publisher pages before camera-ready.

## Honesty checks
- [x] Labels author-constructed, not expert-verified (stated).
- [x] Translations machine-made, not native-checked (stated).
- [x] OCR images rendered and synthetically degraded, not real scans (stated).
- [x] Translated answers not evaluated (stated).
- [x] Corpus defects and post-evaluation corpus extension disclosed.
- [ ] AI-use disclosure added to the Acknowledgment if the venue or IEEE policy requires it.

## Optional, raises acceptance odds
- [ ] One law student checks the 58 gold labels.
- [ ] One native speaker per language checks five translated questions.
- [ ] Evaluate the English pivot (needs Hugging Face access to `ai4bharat/indictrans2-indic-en-dist-200M`; script `eval/run_pivot.py`).
