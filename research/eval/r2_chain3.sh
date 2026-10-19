#!/bin/bash
# Reruns after pinning the embedder in configs.py (the .env default had changed to m-E5, which
# silently broke configurations that left the embedder unset). Waits for r2_queue.sh (WAIT_PID).
export PYTHONIOENCODING=utf-8
PY=venv/Scripts/python.exe
LOG=research/eval/results
while tasklist //FI "PID eq ${WAIT_PID:-0}" 2>/dev/null | grep -q "${WAIT_PID:-none}"; do sleep 30; done
# reproduction check: must give the paper's A0 values (R@5 0.534, MRR@10 0.400, nDCG@10 0.457)
$PY research/eval/run_retrieval.py --configs A0_original --langs en > $LOG/r2_repro_A0.log 2>&1
$PY research/eval/run_retrieval.py --configs A0_original A1_no_rerank A2_bm25 B1_statute B2_statute_hybrid D1_m_dense D2_m_dense_mrerank D3_full L1_no_sections L3_no_m_embed L4_no_rerank L5_en_rerank --langs ext > $LOG/r2_ext_fix.log 2>&1
$PY research/eval/run_retrieval.py --configs L3_no_m_embed --langs en hi te ta kn bn mr > $LOG/r2_L3_fix.log 2>&1
echo CHAIN3_DONE >> $LOG/r2_L3_fix.log
