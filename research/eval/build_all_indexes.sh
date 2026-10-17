#!/bin/bash
# Builds every index used by the ablation study. Run from the repository root.
export PYTHONIOENCODING=utf-8
python research/eval/build_index.py --files-list research/eval/dataset/evaluated_corpus.txt --out research/eval/indexes/window_minilm --chunking window
python research/eval/build_index.py --files-list research/eval/dataset/evaluated_corpus.txt --out research/eval/indexes/statute_minilm --chunking statute
python research/eval/build_index.py --files-list research/eval/dataset/evaluated_corpus.txt --out research/eval/indexes/statute_bgem3 --chunking statute --embedding BAAI/bge-m3 --batch 8
python - <<'PY'
from sentence_transformers import CrossEncoder
CrossEncoder("BAAI/bge-reranker-v2-m3"); print("reranker cached")
PY
