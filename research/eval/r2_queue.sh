#!/bin/bash
# Runs the remaining revision-2 retrieval jobs one after another (16 GB laptop: parallel
# jobs ran out of memory). Run from the repository root:  bash research/eval/r2_queue.sh
export PYTHONIOENCODING=utf-8
PY=venv/Scripts/python.exe
LOG=research/eval/results
# wait for the running leave-one-out job to finish
while tasklist //FI "PID eq ${WAIT_PID:-0}" 2>/dev/null | grep -q "${WAIT_PID:-none}"; do
  sleep 30
done
$PY research/eval/run_retrieval.py --configs L1_no_sections --langs en hi te ta kn bn mr > $LOG/r2_ablation_L1.log 2>&1
$PY research/eval/run_retrieval.py --configs A0_original A1_no_rerank A2_bm25 B1_statute B2_statute_hybrid D1_m_dense \
    D2_m_dense_mrerank D3_full L1_no_sections L3_no_m_embed L4_no_rerank L5_en_rerank --langs ext > $LOG/r2_ext.log 2>&1
$PY research/eval/benchmarks/run_aila.py --fresh --configs A0_original A1_no_rerank A2_bm25 B1_statute B2_statute_hybrid \
    D1_m_dense D2_m_dense_mrerank D3_full L1_no_sections L3_no_m_embed L4_no_rerank L5_en_rerank > $LOG/r2_aila.log 2>&1
echo QUEUE_DONE >> $LOG/r2_aila.log
