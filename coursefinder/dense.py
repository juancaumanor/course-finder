"""Dense (embedding) retrieval with a small static embedding model.

Each course becomes one vector: the model embeds "title. department.
description" (logistics sentences removed). A query is embedded the same way
and courses are ranked by cosine similarity, so a course can match on meaning
even when it shares no words with the query.

Model: minishlab/potion-base-8M via model2vec, a static embedding model
distilled from a sentence transformer. It runs on CPU with numpy only and
encodes the whole catalog in a few seconds.
"""

import numpy as np

from .text import clean_description, split_sentences, strip_query_filler

DEFAULT_MODEL = "minishlab/potion-base-8M"


def dense_text(course):
    return ". ".join(p for p in (
        course.get("title", ""),
        course.get("subject_name", ""),
        clean_description(course.get("description", "")),
    ) if p)


def _normalize(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class DenseIndex:
    def __init__(self, courses, model_name=DEFAULT_MODEL, model=None):
        """`model` = any object with .encode(list_of_str) -> 2D array
        (tests pass a tiny fake); by default the model2vec model is loaded."""
        self.courses = courses
        self.model_name = model_name
        if model is None:
            from model2vec import StaticModel  # optional dependency
            model = StaticModel.from_pretrained(model_name)
        self.model = model
        self.vectors = self.encode([dense_text(c) for c in courses])

    def encode(self, texts):
        return _normalize(self.model.encode(list(texts)))

    def query_vector(self, query):
        return self.encode([strip_query_filler(query) or query])[0]

    def rank(self, query, k=10):
        """Top-k (doc_idx, cosine) pairs."""
        sims = self.vectors @ self.query_vector(query)
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.lexsort((top, -sims[top]))]  # by score, then catalog order
        return [(int(i), float(sims[i])) for i in top]

    def best_sentence(self, course, query_vec):
        """The description sentence closest in meaning to the query."""
        sentences = split_sentences(clean_description(course.get("description", "")))
        if not sentences:
            return ""
        sims = self.encode(sentences) @ query_vec
        return sentences[int(np.argmax(sims))]
