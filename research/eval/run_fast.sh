#!/bin/bash
# Time-boxed remaining runs (multilingual index already built).
export HF_HOME="D:/hf_cache" PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
cd "D:/Head/Minor Project/KnowYourRights"
python research/eval/run_retrieval.py --configs D1_m_dense D3_full --langs en || exit 1
python research/eval/calibrate_abstention.py --config D3_full
python research/eval/significance.py A0_original D3_full
python research/eval/significance.py B1_statute D1_m_dense
python research/eval/significance.py B2_statute_hybrid D3_full
python research/eval/run_retrieval.py --configs A0_original D3_full --langs hi te ta kn bn mr || exit 1
python research/eval/run_generation.py --config D3_full --n-ans 10 --n-ooc 3 || exit 1
python research/eval/summarize_generation.py D3_full
python research/eval/summarize_latency.py A0_original B2_statute_hybrid D3_full
echo FAST_DONE
