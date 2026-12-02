"""Text cleanup and tokenization shared by every retrieval model."""

import re

# Sentences in catalog descriptions that are about logistics, not content.
# They mention other course codes and credit counts, which only add noise.
_BOILERPLATE = re.compile(
    r"^\s*("
    r"(\d+\s*(to|or)\s*)?\d+\s+(undergraduate|graduate|professional)\s+hours?"
    r"|prerequisite"
    r"|same as"
    r"|credit is not given"
    r"|approved for"
    r"|may be repeated"
    r"|restricted to"
    r"|class schedule information"
    r"|students must"
    r")",
    re.IGNORECASE,
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"[a-z0-9]+(?:[+#][+#]?)?")  # keeps c++, c#

STOPWORDS = frozenset("""
a about above after again all also am an and any are as at be because been
before being below between both but by can could did do does doing down during
each etc few for from further had has have having he her here hers him his how
i if in into is it its itself just me more most my no nor not now of off on
once only or other our ours out over own same she should so some such than
that the their theirs them then there these they this those through to too
under until up us very was we were what when where which while who whom why
will with would you your yours
course courses student students topic topics include includes including
introduction intro study studies emphasis use using various related
see
""".split())  # "see": cross-listed courses' descriptions are just "See CS 418."


# Conversational lead-ins people type before the actual interest.
# Removed from queries only, so "machine learning" still matches "learning".
_QUERY_FILLER = re.compile(
    r"^\s*(i\s*(?:'m|am)?\s*(?:want|would like|'d like|wanna|hope|am interested|'m interested|interested)"
    r"(?:\s+(?:to|in))?(?:\s+(?:learn|study|take|know|explore))?"
    r"(?:\s+(?:about|more about|courses? (?:on|about|in)))?"
    r"|courses?\s+(?:on|about|in|for)"
    r"|(?:learn|study)\s+about)\s+",
    re.IGNORECASE,
)


def strip_query_filler(query):
    return _QUERY_FILLER.sub("", query or "", count=1)


def split_sentences(text):
    return [s.strip() for s in _SENTENCE_SPLIT.split(text or "") if s.strip()]


def clean_description(text):
    """Drop logistics sentences (credit hours, prerequisites, cross-listings)."""
    kept = [s for s in split_sentences(text) if not _BOILERPLATE.match(s)]
    return " ".join(kept)


def stem(token):
    """A deliberately light stemmer: plural and a few common suffixes.

    Heavy stemmers (Porter) merge too much on short catalog text, e.g.
    "organic"/"organization". This only folds the forms that clearly mean the
    same thing for course search.
    """
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix, repl in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("s", "")):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "s" and token.endswith(("ss", "us", "is")):
                return token
            return token[: len(token) - len(suffix)] + repl
    return token


def tokenize(text, remove_stopwords=True):
    tokens = _TOKEN.findall((text or "").lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens]


_WORD = re.compile(r"[A-Za-z0-9]+(?:[+#][+#]?)?")


def mark_matches(text, q_terms):
    """Split text into [segment, is_match] pairs; a word matches when its
    stemmed form is a query term. Used to highlight the "why" line."""
    segments, pos = [], 0
    for m in _WORD.finditer(text or ""):
        word = m.group(0).lower()
        if word not in STOPWORDS and stem(word) in q_terms:
            if m.start() > pos:
                segments.append([text[pos:m.start()], False])
            segments.append([m.group(0), True])
            pos = m.end()
    if pos < len(text or ""):
        segments.append([text[pos:], False])
    return segments


def course_text(course, title_weight=2):
    """Searchable text for one course.

    The title is repeated `title_weight` times: a simple field boost, since a
    word in the title says more about the course than one in the description.
    """
    title = course.get("title", "")
    parts = [title] * title_weight
    parts.append(course.get("subject_name", ""))
    parts.append(clean_description(course.get("description", "")))
    return " ".join(parts)
