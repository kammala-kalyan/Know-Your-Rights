#!/bin/bash
# OCR on the simulated captures (GPU) in parallel with the NLI claim check (CPU only), then
# the Mistral judge and the claim report once both are done. Run from the repository root.
export PYTHONIOENCODING=utf-8
PY=venv/Scripts/python.exe
LOG=research/eval/results
( CUDA_VISIBLE_DEVICES="" $PY research/eval/check_claims.py nli > $LOG/r2_claims_nli.log 2>&1 ) &
NLI=$!
$PY research/eval/ocr/realsim.py run > $LOG/r2_realsim_run.log 2>&1
$PY research/eval/ocr/realsim.py score > $LOG/r2_realsim_score.log 2>&1
wait $NLI
$PY research/eval/check_claims.py judge > $LOG/r2_claims_judge.log 2>&1
$PY research/eval/check_claims.py report > $LOG/r2_claims_report.log 2>&1
echo CHAIN2_DONE >> $LOG/r2_claims_report.log
