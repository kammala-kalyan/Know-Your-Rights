#!/bin/bash
# Second job chain (16 GB laptop, little free commit memory): waits for the answer generation
# (WAIT_PID) to finish, then builds and OCRs the realistic simulated captures (M3), then runs the
# claim-level support check (M4). Run from the repository root.
export PYTHONIOENCODING=utf-8
PY=venv/Scripts/python.exe
LOG=research/eval/results
while tasklist //FI "PID eq ${WAIT_PID:-0}" 2>/dev/null | grep -q "${WAIT_PID:-none}"; do sleep 30; done
sleep 330   # let Ollama unload Mistral (5 min keep-alive) before the OCR model loads
$PY research/eval/ocr/realsim.py build > $LOG/r2_realsim_build.log 2>&1
$PY research/eval/ocr/realsim.py run > $LOG/r2_realsim_run.log 2>&1
$PY research/eval/ocr/realsim.py score > $LOG/r2_realsim_score.log 2>&1
$PY research/eval/check_claims.py nli > $LOG/r2_claims_nli.log 2>&1
$PY research/eval/check_claims.py judge > $LOG/r2_claims_judge.log 2>&1
$PY research/eval/check_claims.py report > $LOG/r2_claims_report.log 2>&1
echo CHAIN2_DONE >> $LOG/r2_claims_report.log
