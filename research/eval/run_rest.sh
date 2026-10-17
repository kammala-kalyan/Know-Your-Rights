#!/bin/bash
# Runs after run_bgem3_pipeline.sh: translate route, abstention for D3, generation study.
export HF_HOME="D:/hf_cache" PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
cd "D:/Head/Minor Project/KnowYourRights"
python research/eval/calibrate_abstention.py --config D3_full
for p in "A0_original D3_full" "B2_statute_hybrid D3_full" "B1_statute D1_m_dense" "D1_m_dense D2_m_dense_mrerank"; do python research/eval/significance.py $p; done
python research/eval/translate_queries.py || exit 1
python research/eval/run_retrieval.py --configs C1_translate_route --langs hi te ta kn bn mr || exit 1
python research/eval/run_generation.py --config D3_full --n-ans 16 --n-ooc 4 || exit 1
python research/eval/summarize_generation.py D3_full
echo REST_DONE
