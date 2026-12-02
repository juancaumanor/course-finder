#progress

**Progress Report (Nov 2026):**

**1. Progress made so far**
- Data: Wrote a script that downloads the full Fall 2026 catalog from the public Course Explorer API (one request per subject). The dataset has 9,389 courses across 195 subjects, each with title, department, description and credit hours. Only 3 courses have no description.
- Cleaning: Catalog descriptions end with logistics text (credit hours, prerequisites, "Same as …" cross-listings, grading options). I strip those sentences before indexing so course codes and credit counts don't affect matching. I also strip conversational lead-ins from queries ("I want to learn about …").
- BM25 baseline: Implemented Okapi BM25 from scratch in Python (inverted index, Robertson–Sparck Jones idf, k1 = 1.2, b = 0.75), with a title boost and a light stemmer. It indexes all 9,389 courses in under a second and searches every department at once. Each result shows a short "why it matched" line: the description sentence that shares the most words with the query.
- Unit tests cover text cleaning, the idf formula and ranking on a small hand-made catalog.
- Example: "virtual reality for surgery" returns JOUR 430 (Augmented and Virtual Reality), CS 417 (Extended Reality), BSE 737 (Anatomy through the Virtual Reality Lens), GSD 282 and RST 216, which come from five different departments.

**2. Remaining tasks**
- Query expansion (RM3 pseudo-relevance feedback) on top of BM25.
- Dense retrieval with a small sentence-embedding model, plus a hybrid of BM25 and embedding scores.
- Evaluation: write about 20 interest-style queries, label the relevant courses for each by hand, and compare BM25, BM25 + RM3, dense and hybrid on precision@10 and NDCG@10.
- A simple web page: type an interest and see the top 10 courses with the "why it matched" line.
- Documentation (usage and implementation), code on GitHub, and a tutorial video on Illinois Media Space by the final deadline.

**3. Challenges / issues**
- Vocabulary mismatch, which is the main thing the next steps need to fix. "AR" doesn't match courses that only say "augmented reality", so CS 417 is missing from the results for "3D graphics and AR". "Graphics" also pulls in graphic-design studios.
- Word sense: "surgery" matches veterinary and dental surgery courses (VM 610, CLE 744) as strongly as VR-for-medicine courses. Embeddings and query expansion should help put the query's terms in context.
- Relevance labels: judging about 20 queries against more than 9,000 courses by hand is slow. I plan to label the pooled top 20 results from all methods for each query rather than the whole catalog.
- Grading setup: the app must be easy for graders to install and run, so I'm keeping dependencies small and the baseline uses only the Python standard library.
- I'm working solo. I requested instructor approval for a one-person team in Campuswire #240 and would appreciate confirmation.
