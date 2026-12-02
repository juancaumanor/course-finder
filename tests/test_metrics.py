"""Metric formulas and the why-line highlighter.  python -m unittest discover tests"""

import math
import unittest

from coursefinder.metrics import ndcg_at_k, precision_at_k, reciprocal_rank
from coursefinder.text import mark_matches, tokenize

LABELS = {"A": 2, "B": 1, "C": 0}


class MetricTests(unittest.TestCase):
    def test_precision(self):
        self.assertEqual(precision_at_k(["A", "C", "B", "X"], LABELS, k=4), 0.5)

    def test_ndcg_perfect_and_partial(self):
        self.assertAlmostEqual(ndcg_at_k(["A", "B", "C"], LABELS, k=3), 1.0)
        dcg = 1 / math.log2(2) + 3 / math.log2(3)          # B then A
        ideal = 3 / math.log2(2) + 1 / math.log2(3)        # A then B
        self.assertAlmostEqual(ndcg_at_k(["B", "A"], LABELS, k=2), dcg / ideal)

    def test_ndcg_no_relevant(self):
        self.assertEqual(ndcg_at_k(["X"], {"X": 0}, k=10), 0.0)

    def test_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank(["C", "X", "B"], LABELS), 1 / 3)
        self.assertEqual(reciprocal_rank(["C"], LABELS), 0.0)


class HighlightTests(unittest.TestCase):
    def test_marks_stemmed_words_only(self):
        q = set(tokenize("virtual reality systems"))
        segs = mark_matches("Builds virtual reality systems, not the system.", q)
        self.assertEqual("".join(s for s, _ in segs),
                         "Builds virtual reality systems, not the system.")
        self.assertEqual([s for s, hit in segs if hit],
                         ["virtual", "reality", "systems", "system"])

    def test_empty(self):
        self.assertEqual(mark_matches("", {"x"}), [])


if __name__ == "__main__":
    unittest.main()
