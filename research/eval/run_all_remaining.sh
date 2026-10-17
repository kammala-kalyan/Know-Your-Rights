#!/bin/bash
cd "D:/Head/Minor Project/KnowYourRights"
./eval/run_bgem3_pipeline.sh > research/eval/results/multi_pipeline.log 2>&1 || { echo MULTI_FAILED; exit 1; }
./eval/run_rest.sh > research/eval/results/rest.log 2>&1 || { echo REST_FAILED; exit 1; }
echo ALL_DONE
