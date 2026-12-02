# Course Finder by Interest

Type what you want to learn in plain language, for example *"virtual reality for surgery"* or *"starting my own business"*, and get a ranked list of University of Illinois courses from **every department**. Each result has a short line explaining why it matched.

CS 410 Text Information Systems, Fall 2026 course project · Juanca Umana (juancau2), solo.

**Tutorial video:** https://mediaspace.illinois.edu/media/t/1_tp68urab

The UIUC Course Explorer matches the exact words you type, and related topics are spread across departments under different wording: entrepreneurship courses don't say "starting a business", and UX courses don't say "apps people enjoy". Course Finder searches all **9,389 Fall 2026 courses (195 subjects)** at once with four retrieval methods and lets you compare them:

| Method | Idea |
| --- | --- |
| **BM25** | Classic keyword ranking (Okapi BM25), implemented from scratch |
| **BM25 + RM3** | Expands the query with terms from the top results (pseudo-relevance feedback) |
| **Embeddings** | Ranks by meaning with a small static embedding model (cosine similarity) |
| **Hybrid** (default) | Fuses BM25 and Embeddings with reciprocal rank fusion |

On 20 interest-style test queries the hybrid improves NDCG@10 from 0.669 (BM25) to 0.730 (see [Evaluation](#evaluation)).

---

## Quick start

Requires **Python 3.10+**. On macOS/Linux use `python3` in place of `python`.

```bash
pip install -r requirements.txt     # model2vec + numpy (about 40 MB with the model)
python app.py                       # then open http://127.0.0.1:8000
```

The first start downloads the embedding model (`minishlab/potion-base-8M`, about 30 MB) from Hugging Face and then caches it. After that, startup takes a few seconds and each search a few milliseconds.

**No install at all:** BM25 and BM25 + RM3 use only the Python standard library:

```bash
python app.py --no-dense
```

If `model2vec` is missing, the app starts anyway and offers only those two methods.

## Using it

### Web page

`python app.py` (options: `--port 8080`, `--no-dense`)

1. Type an interest, or click one of the example queries.
2. Choose a method from the drop-down. **Hybrid** is the default.
3. Each result shows the course code (a link to its official Course Explorer page), the title, department and credit hours. It also shows **"Why it matched"**: the description sentence closest to your query, with your words highlighted. Click **Full description** to expand it.
4. With **BM25 + RM3**, the status line shows which expansion terms were added ("also searched for: ...").

The URL keeps the query and method (`/?q=making+video+games&method=rm3`), so a search can be shared or bookmarked.

JSON API: `GET /api/search?q=<text>&method=bm25|rm3|dense|hybrid&k=10` and `GET /api/methods`.

### Command line

```bash
python search.py "machine learning for healthcare"            # hybrid, top 10
python search.py "3D graphics and AR" -m rm3 -k 5              # one method
python search.py "cybersecurity and hacking" -m all            # compare all four
python search.py                                               # interactive prompt
```

### Reproduce the evaluation

```bash
python evaluate.py            # scores every method -> results/eval_summary.md
python evaluate.py pool       # rebuilds the labeling pool (keeps existing labels)
```

### Refresh the course data

```bash
python scrape_catalog.py                         # Fall 2026, all subjects (~2 min)
python scrape_catalog.py --year 2027 --term spring
python scrape_catalog.py --subjects CS ECE --out data/test.jsonl
```

### Tests

```bash
python -m unittest discover tests                # 21 tests, no network needed
```

---

## How it works

```
Course Explorer API ──► scrape_catalog.py ──► data/courses.jsonl (9,389 courses)
                                                    │
                             text.py: drop logistics sentences, tokenize,
                             stopwords, light stemming, title boost
                                                    │
                 ┌──────────────────┬───────────────┴──────┬──────────────────┐
              bm25.py            rm3.py               dense.py         searcher.py
           inverted index   BM25 top-10 → expand   static embeddings   hybrid = RRF of
                            query → BM25 again     + cosine            BM25 and dense
                 └──────────────────┴───────────────┬──────┴──────────────────┘
                                                    │
                         app.py (web page + JSON API) · search.py (CLI) · evaluate.py
```

### 1. Data (`scrape_catalog.py`)
The public Course Explorer REST API returns one XML document per subject. With `?mode=cascade`, that document includes every course's title, description and credit hours, so the full catalog takes about 200 requests (with a 0.5 s pause between them). The output is one JSON object per course in `data/courses.jsonl`. Only 3 of 9,389 courses have no description.

### 2. Text processing (`coursefinder/text.py`)
- **Logistics removal:** catalog descriptions end with sentences such as "3 undergraduate hours.", "Prerequisite: CS 225.", "Same as ECE 448." and "Approved for S/U grading only.". These carry course codes and credit counts but say nothing about the topic, so they are dropped before indexing.
- **Tokenizing:** text is lowercased and split into alphanumeric tokens, keeping `c++` and `c#`. A stopword list adds catalog filler ("course", "students", "introduction", "see") to the usual English words.
- **Light stemming:** only plurals and `-ing` are folded ("systems" → "system", "studies" → "study", "learning" → "learn"). A full Porter stemmer merges unrelated words in short texts, such as "organic" and "organization".
- **Title boost:** the title is indexed twice, because a word in the title says more about a course than the same word in its description.
- **Query clean-up:** conversational lead-ins such as "I want to learn about" are removed from queries only, so "machine learning" still matches "learning".

### 3. BM25 (`coursefinder/bm25.py`)
Okapi BM25 over an inverted index, with k1 = 1.2 and b = 0.75:

    score(q, d) = Σ_t  w(t) · idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
    idf(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))

`w(t)` is the term's count in the query, or its RM3 weight (below).

### 4. RM3 query expansion (`coursefinder/rm3.py`)
1. Run the query with BM25 and treat the top 10 courses as relevant.
2. Relevance model: P(w|R) = Σ_d P(d|Q)·P(w|d), where P(w|d) = tf/|d| and P(d|Q) is the BM25 score normalized over those 10 courses.
3. Keep the 10 most probable terms and mix them with the original query: P'(w|Q) = 0.5·P(w|Q) + 0.5·P(w|R).
4. Rank again with BM25, using P'(w|Q) as the query weights.

### 5. Embeddings (`coursefinder/dense.py`)
Each course is embedded as "title. department. description" with [model2vec](https://github.com/MinishLab/model2vec) `potion-base-8M`. This is a static embedding model distilled from a sentence transformer: 256 dimensions, CPU only, about 30 MB. Courses are ranked by cosine similarity to the embedded query. Because similarity is based on meaning, "starting my own business" ranks *Introduction to Entrepreneurship* and *New Venture Creation* at the top, even though their titles share no words with the query.

### 6. Hybrid (`coursefinder/searcher.py`)
Reciprocal rank fusion of the BM25 and Embeddings rankings (top 100 from each):

    score(d) = Σ_methods 1 / (60 + rank_method(d))

RRF needs no score normalization. That matters here, because BM25 scores are unbounded while cosine similarities lie in [−1, 1].

### 7. "Why it matched"
For BM25 and RM3, the line is the description sentence that shares the most query terms. For Embeddings and Hybrid, it is the sentence whose embedding is closest to the query. Words whose stem matches a query term are highlighted.

---

## Evaluation

**Setup:**
- **Queries:** 20 interest-style queries ([`data/eval/queries.tsv`](data/eval/queries.tsv)), written the way a student would describe an interest. They cover engineering, sciences, business, arts, health and languages.
- **Pooling:** for each query, every course that any method ranks in its top 10 was judged: 350 query–course pairs in total. With this pooling depth, P@10 and NDCG@10 for these four methods use no unjudged courses.
- **Labels:** 2 = highly relevant, 1 = partly relevant, 0 = not relevant, in [`data/eval/labels.csv`](data/eval/labels.csv). The labels were first drafted with the help of an AI assistant, then reviewed by hand by the author.
- **Metrics** ([`coursefinder/metrics.py`](coursefinder/metrics.py)): P@10 (labels ≥ 1 count as relevant), NDCG@10 (gain 2^label − 1), and MRR.

| Method | P@10 | NDCG@10 | MRR |
| --- | --- | --- | --- |
| BM25 | 0.585 | 0.669 | 0.950 |
| BM25 + RM3 | 0.635 | 0.701 | 1.000 |
| Embeddings | 0.675 | 0.729 | 0.863 |
| **Hybrid (BM25 + Embeddings)** | 0.655 | **0.730** | 0.975 |

Per-query results are in [`results/eval_per_query.csv`](results/eval_per_query.csv).

**What the numbers show:**
- **Embeddings fix vocabulary mismatch.** NDCG@10 rises from 0.25 to 0.96 for "starting my own business", from 0.33 to 0.85 for "cybersecurity and hacking", and from 0.31 to 0.66 for "designing apps that people enjoy using". Those courses use different words from the query: *entrepreneurship*, *computer security*, *usability* / *UX*.
- **Embeddings hurt when exact keywords matter.** For "making video games", NDCG@10 falls from 0.98 to 0.43: game-adjacent courses (Gender in Gaming, motion graphics, digital video) outrank core development courses such as CS 415 and GSD 403. For "personal finance and investing", it falls from 0.88 to 0.61, with Corporate Finance and Investment Banking ranked near the top.
- **RM3 helps on average but can drift.** For "machine learning for healthcare", most top-10 feedback courses are general ML courses. The expansion terms come out generic (*engineer, data, application, algorithm*), and both health-specific courses fall out of the top 10 (NDCG@10 drops from 0.83 to 0.26).
- **The hybrid is the most consistent.** It matches the best mean NDCG@10, keeps BM25's high MRR (the first relevant course is usually ranked first), and avoids the worst failures of the embeddings. That is why it is the default.

## Limitations and future work
- **Abbreviations:** "AR" does not match courses that only say "augmented reality". An abbreviation list or a larger embedding model would help.
- **Cross-listed courses** (e.g. CS 418 / CSE 427) appear as separate results. They could be merged into one result.
- **The evaluation is small:** 20 queries, judged by one person. The differences between RM3, Embeddings and Hybrid are within what a few queries can change.
- **Untuned parameters:** BM25 k1/b, RM3 weights and the RRF constant use standard defaults.
- **Possible extensions:** filters for course level and department, and "more like this course" recommendations.

## Project layout

```
app.py                 web page server (standard library http.server)
search.py              command-line search
evaluate.py            pooling + P@10 / NDCG@10 / MRR evaluation
scrape_catalog.py      downloads the catalog from Course Explorer
coursefinder/
  text.py              cleaning, tokenizing, stemming, highlighting
  bm25.py              inverted index + Okapi BM25
  rm3.py               RM3 pseudo-relevance feedback
  dense.py             model2vec embeddings + cosine ranking
  searcher.py          one interface for all four methods, hybrid (RRF)
  metrics.py           P@k, NDCG@k, MRR
static/index.html      the search page
data/courses.jsonl     Fall 2026 catalog (9,389 courses)
data/eval/             queries and relevance labels
results/               evaluation output
tests/                 unit tests (python -m unittest discover tests)
docs/                  progress report, video script
```

## Data source
Course data comes from the public [UIUC Course Explorer API](https://courses.illinois.edu/cisapp/explorer/catalog.xml) (Fall 2026 catalog). Course links open the official Course Explorer pages.
