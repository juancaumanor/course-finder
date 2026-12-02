"""Ranking metrics. Labels are graded: 0 = not, 1 = partly, 2 = highly relevant.

P@k     fraction of the top k with label >= 1
NDCG@k  DCG@k / ideal DCG@k, gain = 2^label - 1, discount = log2(rank + 1);
        the ideal ranking uses every judged course for the query
MRR     1 / rank of the first course with label >= 1 (0 if none in the run)

Unjudged courses count as label 0.
"""

import math


def precision_at_k(ranked_ids, labels, k=10):
    return sum(1 for d in ranked_ids[:k] if labels.get(d, 0) >= 1) / k


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked_ids, labels, k=10):
    gains = [2 ** labels.get(d, 0) - 1 for d in ranked_ids[:k]]
    ideal = sorted((2 ** v - 1 for v in labels.values()), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(gains) / best if best > 0 else 0.0


def reciprocal_rank(ranked_ids, labels):
    for i, d in enumerate(ranked_ids, 1):
        if labels.get(d, 0) >= 1:
            return 1.0 / i
    return 0.0
