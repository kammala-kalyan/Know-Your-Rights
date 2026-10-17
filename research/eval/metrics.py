"""
Retrieval metrics and significance helpers.

Relevance is defined by TEXT COVERAGE, not by label equality, so that chunkings that do
not carry section labels (the original 500-word windows) are scored on the same footing
as section-aware chunks. A retrieved chunk "covers" a gold section when at least
COVER_THRESHOLD of the section's opening word 6-grams (first GOLD_WORDS words) occur in
the chunk text.
"""

from __future__ import annotations

import math
import random
import re
from typing import Iterable, Sequence

GOLD_WORDS = 100
NGRAM = 6
COVER_THRESHOLD = 0.5

_WS = re.compile(r"\s+")
_TAG = re.compile(r"^\[[A-Z]+ s\.[0-9A-Z]+\]\s*")


def _norm_words(text: str) -> list[str]:
    text = _TAG.sub("", text)
    return _WS.sub(" ", text).strip().lower().split(" ")


def _ngrams(words: Sequence[str], n: int = NGRAM) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def gold_signature(section_text: str) -> set[tuple[str, ...]]:
    return _ngrams(_norm_words(section_text)[:GOLD_WORDS])


def covers(chunk_text: str, signature: set[tuple[str, ...]]) -> bool:
    if not signature:
        return False
    chunk_grams = _ngrams(_norm_words(chunk_text))
    return len(signature & chunk_grams) / len(signature) >= COVER_THRESHOLD


def per_question_metrics(
    ranked_chunk_texts: Sequence[str],
    gold_signatures: Sequence[set[tuple[str, ...]]],
    recall_k: int = 5,
    rank_k: int = 10,
) -> dict[str, float]:
    """Recall@recall_k, MRR@rank_k and nDCG@rank_k for one answerable question."""
    covered_by_rank: list[set[int]] = []
    for text in ranked_chunk_texts[:rank_k]:
        covered_by_rank.append({i for i, sig in enumerate(gold_signatures) if covers(text, sig)})

    # Recall@k: share of gold sections covered by some chunk in the top k
    top = set().union(*covered_by_rank[:recall_k]) if covered_by_rank else set()
    recall = len(top) / len(gold_signatures)

    # MRR@rank_k
    mrr = 0.0
    for rank, cov in enumerate(covered_by_rank, start=1):
        if cov:
            mrr = 1.0 / rank
            break

    # nDCG@rank_k: a chunk is relevant only for gold sections not covered earlier
    seen: set[int] = set()
    dcg = 0.0
    for rank, cov in enumerate(covered_by_rank, start=1):
        new = cov - seen
        if new:
            dcg += 1.0 / math.log2(rank + 1)
            seen |= new
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(gold_signatures), rank_k) + 1))
    ndcg = dcg / ideal if ideal else 0.0
    return {f"recall@{recall_k}": recall, f"mrr@{rank_k}": mrr, f"ndcg@{rank_k}": ndcg}


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap confidence interval for the mean."""
    rng = random.Random(seed)
    k = len(values)
    if k == 0:
        return float("nan"), float("nan")
    means = sorted(mean(rng.choices(values, k=k)) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired_bootstrap_p(a: Sequence[float], b: Sequence[float], n: int = 5000, seed: int = 0) -> float:
    """Two-sided paired bootstrap p-value for mean(a) - mean(b) != 0."""
    assert len(a) == len(b)
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    observed = mean(diffs)
    centred = [d - observed for d in diffs]
    k = len(diffs)
    extreme = sum(abs(mean(rng.choices(centred, k=k))) >= abs(observed) for _ in range(n))
    return (extreme + 1) / (n + 1)
