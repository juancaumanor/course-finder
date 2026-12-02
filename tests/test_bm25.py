"""Run with:  python -m unittest discover tests"""

import math
import unittest

from coursefinder.bm25 import BM25Index
from coursefinder.text import clean_description, stem, strip_query_filler, tokenize

TINY = [
    {"id": "CS 417", "title": "Introduction to Extended Reality", "subject_name": "Computer Science",
     "description": "Virtual reality and augmented reality systems. 3 undergraduate hours. Prerequisite: CS 225."},
    {"id": "BSE 737", "title": "Anatomy through the Virtual Reality Lens", "subject_name": "Biomedical",
     "description": "Surgical anatomy taught with immersive headsets."},
    {"id": "HIST 100", "title": "Global History", "subject_name": "History",
     "description": "Survey of world history. Same as GLBL 100."},
]


class TextTests(unittest.TestCase):
    def test_boilerplate_removed(self):
        cleaned = clean_description(TINY[0]["description"])
        self.assertEqual(cleaned, "Virtual reality and augmented reality systems.")

    def test_stem(self):
        self.assertEqual(stem("systems"), "system")
        self.assertEqual(stem("studies"), "study")
        self.assertEqual(stem("learning"), "learn")
        self.assertEqual(stem("class"), "class")      # no 'ss' stripping
        self.assertEqual(stem("analysis"), "analysis")

    def test_query_filler(self):
        self.assertEqual(strip_query_filler("I want to learn about 3D graphics"), "3D graphics")
        self.assertEqual(strip_query_filler("I'm interested in robotics"), "robotics")
        self.assertEqual(strip_query_filler("courses on machine learning"), "machine learning")
        self.assertEqual(strip_query_filler("machine learning"), "machine learning")

    def test_tokenize_drops_stopwords_keeps_cpp(self):
        self.assertEqual(tokenize("Intro to the C++ language"), ["c++", "language"])


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index(TINY)

    def test_idf_rare_term_higher(self):
        # "virtual" is in 2 of 3 docs, "surgical" in 1 -> surgical is rarer
        self.assertGreater(self.index.idf["surgical"], self.index.idf["virtual"])

    def test_idf_formula(self):
        n, df = 3, 1
        self.assertAlmostEqual(self.index.idf["surgical"],
                               math.log(1 + (n - df + 0.5) / (df + 0.5)))

    def test_ranking(self):
        ids = [r["id"] for r in self.index.search("virtual reality surgical")]
        self.assertEqual(ids[0], "BSE 737")     # matches all three terms
        self.assertIn("CS 417", ids)
        self.assertNotIn("HIST 100", ids)       # no shared terms

    def test_why_sentence(self):
        top = self.index.search("augmented reality")[0]
        self.assertEqual(top["id"], "CS 417")
        self.assertIn("augmented reality", top["why"].lower())

    def test_unknown_query(self):
        self.assertEqual(self.index.search("zzzz qqqq"), [])


if __name__ == "__main__":
    unittest.main()
