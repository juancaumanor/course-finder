"""RM3 pseudo-relevance feedback (Lavrenko & Croft relevance model + query mix).

1. Run the original query with BM25 and treat the top `fb_docs` courses as
   relevant.
2. Relevance model:  P(w|R) = sum_d P(d|Q) * P(w|d)
     P(w|d) = tf(w,d) / |d|           (maximum-likelihood document model)
     P(d|Q) = BM25 score of d, normalized over the feedback docs
3. Keep the `fb_terms` most probable terms and renormalize.
4. Mix with the original query (RM3):
     P'(w|Q) = orig_weight * P(w|Q) + (1 - orig_weight) * P(w|R)
5. Score every course with BM25 using P'(w|Q) as query term weights.

Expansion terms are what fix vocabulary mismatch: a query about "AR" whose top
courses say "augmented reality" gains "augment" and "reality" as terms.
"""

from collections import Counter


def rm3_weights(index, q_terms, fb_docs=10, fb_terms=10, orig_weight=0.5):
    """Expanded query as {term: weight}; weights sum to 1."""
    if not q_terms:
        return {}
    q_count = Counter(q_terms)
    q_total = sum(q_count.values())
    original = {t: c / q_total for t, c in q_count.items()}

    feedback = index.rank(q_terms, fb_docs)
    if not feedback:
        return original
    total_score = sum(s for _, s in feedback)

    relevance = Counter()
    for doc, score in feedback:
        p_doc = score / total_score
        length = index.doc_len[doc]
        for term, tf in index.doc_tf[doc].items():
            relevance[term] += p_doc * tf / length

    top = relevance.most_common(fb_terms)
    top_total = sum(p for _, p in top)
    expansion = {t: p / top_total for t, p in top}

    mixed = Counter()
    for t, p in original.items():
        mixed[t] += orig_weight * p
    for t, p in expansion.items():
        mixed[t] += (1 - orig_weight) * p
    return dict(mixed)
