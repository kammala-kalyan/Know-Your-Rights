#!/bin/bash
# Multilingual index + retrieval runs. HF cache on D: because C: is full.
export HF_HOME="D:/hf_cache" PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
cd "D:/Head/Minor Project/KnowYourRights"
rm -rf research/eval/indexes/statute_e5
python research/eval/build_index.py --out research/eval/indexes/statute_e5 --chunking statute --embedding intfloat/multilingual-e5-small --passage-prefix "passage: " --batch 16 || exit 1
python research/eval/run_retrieval.py --configs D1_m_dense D2_m_dense_mrerank D3_full --langs en || exit 1
python research/eval/run_retrieval.py --configs A0_original B2_statute_hybrid D1_m_dense D3_full --langs hi te ta kn bn mr || exit 1
echo PIPELINE_DONE
