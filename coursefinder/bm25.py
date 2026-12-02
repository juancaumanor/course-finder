"""Okapi BM25 over the course catalog, implemented from scratch.

score(q, d) = sum over query terms t of
    w(t) * idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

with the non-negative Robertson-Sparck Jones idf
    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

w(t) is the query term weight: its count in the query for plain BM25, or the
expanded-query probability for RM3 (see rm3.py).
"""

import json
import math
from collections import Counter, defaultdict

from .text import (clean_description, course_text, mark_matches,
                   split_sentences, strip_query_filler, tokenize)


def load_courses(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def query_terms(query):
    """Query string -> terms, with conversational lead-ins removed."""
    return tokenize(strip_query_filler(query))


class BM25Index:
    def __init__(self, courses, k1=1.2, b=0.75, title_weight=2):
        self.courses = courses
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)  # term -> [(doc_idx, tf), ...]
        self.doc_len = []
        self.doc_tf = []                   # per-doc Counter, used by RM3
        for i, course in enumerate(courses):
            tf = Counter(tokenize(course_text(course, title_weight)))
            self.doc_tf.append(tf)
            self.doc_len.append(sum(tf.values()))
            for term, count in tf.items():
                self.postings[term].append((i, count))
        self.n_docs = len(courses)
        self.avgdl = sum(self.doc_len) / max(self.n_docs, 1)
        self.idf = {
            t: math.log(1 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.postings.items()
        }

    def score(self, weights):
        """{doc_idx: score} for every doc matching any query term.

        `weights` is either a list of query terms (weight = count) or a
        {term: weight} dict (e.g. an RM3-expanded query).
        """
        if not isinstance(weights, dict):
            weights = Counter(weights)
        scores = defaultdict(float)
        k1, b, avgdl = self.k1, self.b, self.avgdl
        for term, w in weights.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc, tf in self.postings[term]:
                norm = k1 * (1 - b + b * self.doc_len[doc] / avgdl)
                scores[doc] += w * idf * tf * (k1 + 1) / (tf + norm)
        return scores

    def rank(self, weights, k=10):
        """Top-k (doc_idx, score) pairs, ties broken by catalog order."""
        scores = self.score(weights)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]

    def search(self, query, k=10):
        """Top-k results as dicts: course fields + score + matched terms + why."""
        q_terms = query_terms(query)
        return [result_dict(self.courses[d], s, set(q_terms))
                for d, s in self.rank(q_terms, k)]


COURSE_URL = "https://courses.illinois.edu/schedule/terms/{subject}/{number}"


def result_dict(course, score, q_terms, why=None):
    why = why if why is not None else best_sentence(course, q_terms)
    return {
        **course,
        "score": round(float(score), 4),
        "matched_terms": sorted(q_terms & set(tokenize(course_text(course, 1)))),
        "why": why,
        "why_marked": mark_matches(why, q_terms),
        "url": COURSE_URL.format(subject=course.get("subject", ""),
                                 number=course.get("number", "")),
    }


def best_sentence(course, query_terms):
    """The description sentence sharing the most query terms (the "why")."""
    best, best_hits = "", 0
    for sent in split_sentences(clean_description(course.get("description", ""))):
        hits = len(query_terms & set(tokenize(sent)))
        if hits > best_hits:
            best, best_hits = sent, hits
    if not best and query_terms & set(tokenize(course.get("title", ""))):
        return f"Title matches: {course.get('title', '')}"
    return best
