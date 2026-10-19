#!/bin/bash
# Waits for r2_chain3.sh to finish (marker line), then runs AILA in the official setting.
export PYTHONIOENCODING=utf-8
until grep -q CHAIN3_DONE research/eval/results/r2_L3_fix.log 2>/dev/null; do sleep 60; done
venv/Scripts/python.exe research/eval/benchmarks/aila_official.py > research/eval/results/r2_aila_official.log 2>&1
echo CHAIN4_DONE >> research/eval/results/r2_aila_official.log
