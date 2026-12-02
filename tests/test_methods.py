"""RM3, dense, hybrid and method switching.  python -m unittest discover tests

The dense tests use a tiny fake embedding model (letter counts), so they run
without model2vec or a network connection.
"""

import unittest

import numpy as np

from coursefinder.bm25 import BM25Index
from coursefinder.rm3 import rm3_weights
from coursefinder.searcher import CourseSearcher

from test_bm25 import TINY


class FakeModel:
    """Embeds text as its a-z letter counts: crude, but deterministic."""

    def encode(self, texts):
        out = np.zeros((len(texts), 26), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t.lower():
                if "a" <= ch <= "z":
                    out[i, ord(ch) - 97] += 1
        return out


class RM3Tests(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index(TINY)

    def test_weights_sum_to_one_and_keep_query(self):
        w = rm3_weights(self.index, ["surgical"], fb_docs=1, fb_terms=5)
        self.assertAlmostEqual(sum(w.values()), 1.0, places=6)
        self.assertIn("surgical", w)
        self.assertGreaterEqual(w["surgical"], 0.5)   # orig_weight = 0.5

    def test_expansion_comes_from_feedback_doc(self):
        # the only course matching "surgical" is BSE 737, which says "anatomy"
        w = rm3_weights(self.index, ["surgical"], fb_docs=1, fb_terms=10)
        self.assertIn("anatomy", w)
        self.assertNotIn("history", w)

    def test_empty_query(self):
        self.assertEqual(rm3_weights(self.index, []), {})


class SearcherTests(unittest.TestCase):
    def test_without_dense(self):
        s = CourseSearcher(TINY, use_dense=False)
        self.assertEqual(s.methods, ["bm25", "rm3"])
        with self.assertRaises(ValueError):
            s.rank("virtual reality", "hybrid")
        self.assertEqual(s.search("surgical anatomy", "rm3")[0]["id"], "BSE 737")

    def test_dense_and_hybrid_with_fake_model(self):
        s = CourseSearcher(TINY, dense_model=FakeModel())
        self.assertEqual(s.methods, ["bm25", "rm3", "dense", "hybrid"])
        dense = s.rank("virtual reality headsets", "dense", k=3)
        self.assertEqual(len(dense), 3)
        scores = [x[1] for x in dense]
        self.assertEqual(scores, sorted(scores, reverse=True))
        hybrid = s.search("virtual reality", "hybrid", k=3)
        self.assertEqual({r["id"] for r in hybrid[:2]}, {"CS 417", "BSE 737"})
        self.assertTrue(all(r["why"] for r in hybrid[:2]))

    def test_rrf_score_formula(self):
        s = CourseSearcher(TINY, dense_model=FakeModel())
        top_doc, top_score = s.rank("virtual reality", "hybrid", k=1)[0]
        # best possible fused score = ranked 1st by both methods
        self.assertLessEqual(top_score, 2 / 61 + 1e-12)
        self.assertGreater(top_score, 1 / 61)


if __name__ == "__main__":
    unittest.main()
