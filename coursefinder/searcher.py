"""One entry point for all four retrieval methods.

    bm25    Okapi BM25 (bm25.py)
    rm3     BM25 + RM3 pseudo-relevance feedback (rm3.py)
    dense   cosine similarity of static embeddings (dense.py)
    hybrid  reciprocal rank fusion of BM25 and dense

Reciprocal rank fusion (Cormack et al., 2009):
    score(d) = sum over methods m of 1 / (RRF_K + rank_m(d))
It needs no score normalization, which matters because BM25 scores are
unbounded while cosine similarities sit in [-1, 1].

The dense model is optional: without model2vec installed, bm25 and rm3 still
work and `dense_error` says why the other two are unavailable.
"""

from collections import defaultdict

from .bm25 import BM25Index, query_terms, result_dict
from .rm3 import rm3_weights

METHODS = {
    "bm25": "BM25",
    "rm3": "BM25 + RM3",
    "dense": "Embeddings",
    "hybrid": "Hybrid (BM25 + embeddings)",
}
RRF_K = 60
FUSION_DEPTH = 100  # how many results from each method go into the fusion


class CourseSearcher:
    def __init__(self, courses, use_dense=True, k1=1.2, b=0.75,
                 fb_docs=10, fb_terms=10, orig_weight=0.5, dense_model=None):
        self.courses = courses
        self.bm25 = BM25Index(courses, k1=k1, b=b)
        self.rm3_params = dict(fb_docs=fb_docs, fb_terms=fb_terms,
                               orig_weight=orig_weight)
        self.dense, self.dense_error = None, None
        if use_dense:
            try:
                from .dense import DenseIndex
                self.dense = DenseIndex(courses, model=dense_model)
            except Exception as err:  # missing package, no network, ...
                self.dense_error = f"{type(err).__name__}: {err}"

    @property
    def methods(self):
        """Methods usable right now, in display order."""
        return [m for m in METHODS if self.dense or m in ("bm25", "rm3")]

    def expansion(self, query):
        """RM3 expansion terms not in the original query, highest weight first."""
        q = query_terms(query)
        weights = rm3_weights(self.bm25, q, **self.rm3_params)
        return [t for t, _ in sorted(weights.items(), key=lambda x: -x[1])
                if t not in set(q)]

    def rank(self, query, method="bm25", k=10):
        """Top-k (doc_idx, score) pairs for one method."""
        if method not in self.methods:
            raise ValueError(f"method {method!r} not available "
                             f"(available: {', '.join(self.methods)})")
        if method == "bm25":
            return self.bm25.rank(query_terms(query), k)
        if method == "rm3":
            weights = rm3_weights(self.bm25, query_terms(query), **self.rm3_params)
            return self.bm25.rank(weights, k)
        if method == "dense":
            return self.dense.rank(query, k)
        # hybrid
        fused = defaultdict(float)
        for ranked in (self.bm25.rank(query_terms(query), FUSION_DEPTH),
                       self.dense.rank(query, FUSION_DEPTH)):
            for rank, (doc, _) in enumerate(ranked, 1):
                fused[doc] += 1.0 / (RRF_K + rank)
        return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]

    def search(self, query, method="bm25", k=10):
        """Top-k results as dicts with course fields, score, matched terms, why."""
        q_set = set(query_terms(query))
        ranked = self.rank(query, method, k)
        q_vec = self.dense.query_vector(query) if method in ("dense", "hybrid") else None
        results = []
        for doc, score in ranked:
            course = self.courses[doc]
            why = None
            if q_vec is not None:
                why = self.dense.best_sentence(course, q_vec)
            results.append(result_dict(course, score, q_set, why))
        return results
