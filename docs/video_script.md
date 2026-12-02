# Tutorial video script: Course Finder by Interest

Target length is 8–10 minutes. Record your screen and voice, for example with Zoom (record to computer) or the Windows Snipping Tool's screen recording, then upload to Illinois Media Space. Put the video link in the TextData post.

Before recording:
- Open a terminal in the project folder.
- Run `python app.py` once, so the model is already downloaded and startup is fast.
- Use a large font in the terminal and zoom the browser to about 125%.

---

### 1. Intro (≈45 s)
**Show:** the GitHub README.
**Say:** "I'm Juanca Umana, and this is Course Finder by Interest, my CS 410 project. Course Explorer matches the exact words you type, and related topics are spread across departments under different wording. If you're interested in VR for medicine, you'd have to search one department at a time and guess the right terms. Course Finder lets you describe what you want to learn and ranks all 9,389 Fall 2026 courses from every department."

### 2. Install and start (≈1 min)
**Show:** the terminal.
```
pip install -r requirements.txt
python app.py
```
**Say:**
- "The only dependency is model2vec, a small embedding library. The first run downloads a 30 MB model."
- "Without it, `python app.py --no-dense` still runs BM25 and RM3 using only the standard library."
- Point at the startup line: "It indexes 9,389 courses in a couple of seconds."

### 3. Basic search (≈1.5 min)
**Show:** the browser at http://127.0.0.1:8000.
- Type **virtual reality for surgery**. Point out that the results come from five departments: Computer Science, Journalism, the medical school (BSE 737 Anatomy through VR) and more.
- Explain one result: the course code links to the official Course Explorer page, then the department and credit hours, then **"Why it matched"**, the closest sentence with your words highlighted.
- Open **Full description** on one result.

### 4. Comparing the four methods (≈3 min)
Use the drop-down. For each method, run the query and say one line.
- **starting my own business**
  - **BM25:** "Keyword matching. It picks up 'business' courses that aren't about starting one, such as Business Planning in Audiology."
  - **Embeddings:** "Matches on meaning. The top three are now Introduction to Entrepreneurship, Entrepreneurship: From Startup to Growth, and New Venture Creation. Their titles share no words with my query."
- **3D graphics and AR**
  - **BM25 + RM3:** point at "also searched for: …" and say "RM3 takes the top 10 results and expands the query with their most common words."
- **making video games**
  - **Embeddings, then Hybrid:** "Embeddings can drift. Here they rank Gender in Gaming above the core game-development courses. The hybrid combines BM25 and embeddings with reciprocal rank fusion, which is why it's the default."

### 5. Command line (≈45 s)
```
python search.py "cybersecurity and hacking" -m all -k 5
```
**Say:** "The same four methods are available from the command line. `-m all` shows them side by side."

### 6. Evaluation (≈1.5 min)
```
python evaluate.py
```
**Show:** the results table, then `data/eval/labels.csv` briefly.
**Say:**
- "I wrote 20 interest-style queries, pooled every course any method ranked in its top 10, and labeled the 350 pairs as 0, 1 or 2."
- "The hybrid improves NDCG@10 from 0.67 with BM25 to 0.73."
- "The biggest gains are on vocabulary-mismatch queries, like 'starting my own business', which goes from 0.25 to 0.96."

### 7. How it's built (≈1 min)
**Show:** the `coursefinder/` folder.
**Say:**
- `scrape_catalog.py`: "downloads the catalog from the Course Explorer API."
- `text.py`: "cleaning, including removing credit-hour and prerequisite sentences."
- `bm25.py`: "BM25 from scratch."
- `rm3.py`, `dense.py`, and `searcher.py` for the hybrid.
- Finish with: "There are 21 unit tests, which you run with `python -m unittest discover tests`."

### 8. Wrap-up (≈30 s)
**Say:**
- "Limitations: abbreviations like 'AR' still don't match 'augmented reality', cross-listed courses show up twice, and the evaluation is small."
- "Future work: level and department filters, and merging cross-listings."
- "Thanks for watching."
