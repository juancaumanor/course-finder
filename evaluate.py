"""Evaluate the four retrieval methods on hand-labeled interest queries.

Two steps:

    python evaluate.py pool
        Runs every method on data/eval/queries.tsv and writes the union of
        their top-10 results per query (the "pool") to data/eval/labels.csv,
        with an empty `label` column. Existing labels are kept, so this is
        safe to re-run after adding queries.

    (fill in labels.csv: 2 = highly relevant, 1 = partly relevant, 0 = not)

    python evaluate.py
        Scores each method with P@10, NDCG@10 and MRR and writes
        results/eval_summary.csv, results/eval_per_query.csv and
        results/eval_summary.md.

Pooling to depth 10 means every course any method ranks in its top 10 is
judged, so P@10 and NDCG@10 for these four methods use no unjudged courses.
"""

import argparse
import csv
import os
import sys
from statistics import mean

from coursefinder.bm25 import load_courses
from coursefinder.metrics import ndcg_at_k, precision_at_k, reciprocal_rank
from coursefinder.searcher import METHODS, CourseSearcher
from coursefinder.text import clean_description

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "courses.jsonl")
QUERIES = os.path.join(HERE, "data", "eval", "queries.tsv")
LABELS = os.path.join(HERE, "data", "eval", "labels.csv")
RESULTS = os.path.join(HERE, "results")
K = 10
LABEL_FIELDS = ["qid", "query", "course_id", "title", "found_by", "label", "description"]


def load_queries(path=QUERIES):
    with open(path, encoding="utf-8") as f:
        return [tuple(line.rstrip("\n").split("\t", 1)) for line in f if line.strip()]


def load_label_rows(path=LABELS):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def make_pool(searcher, queries):
    old = {(r["qid"], r["course_id"]): r["label"] for r in load_label_rows()}
    by_id = {c["id"]: c for c in searcher.courses}
    rows = []
    for qid, query in queries:
        best_rank, found_by = {}, {}
        for m in searcher.methods:
            for rank, (doc, _) in enumerate(searcher.rank(query, m, K), 1):
                cid = searcher.courses[doc]["id"]
                best_rank[cid] = min(rank, best_rank.get(cid, K + 1))
                found_by.setdefault(cid, []).append(m)
        for cid in sorted(best_rank, key=lambda c: (best_rank[c], c)):
            course = by_id[cid]
            desc = clean_description(course["description"])
            rows.append({
                "qid": qid, "query": query, "course_id": cid,
                "title": course["title"], "found_by": " ".join(found_by[cid]),
                "label": old.get((qid, cid), ""),
                "description": desc if len(desc) <= 300 else desc[:297] + "...",
            })
    os.makedirs(os.path.dirname(LABELS), exist_ok=True)
    with open(LABELS, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        w.writeheader()
        w.writerows(rows)
    todo = sum(1 for r in rows if r["label"] == "")
    print(f"Pool: {len(rows)} (query, course) pairs for {len(queries)} queries, "
          f"{todo} still to label -> {LABELS}")


def load_qrels():
    qrels, missing = {}, 0
    for r in load_label_rows():
        if r["label"].strip() == "":
            missing += 1
            continue
        qrels.setdefault(r["qid"], {})[r["course_id"]] = int(r["label"])
    return qrels, missing


def evaluate(searcher, queries):
    qrels, missing = load_qrels()
    if missing:
        print(f"Warning: {missing} pooled courses have no label yet "
              f"(counted as not relevant).", file=sys.stderr)
    per_query, summary = [], []
    for m in searcher.methods:
        p, n, rr, unjudged = [], [], [], 0
        for qid, query in queries:
            labels = qrels.get(qid, {})
            ranked = [searcher.courses[d]["id"] for d, _ in searcher.rank(query, m, K)]
            unjudged += sum(1 for c in ranked if c not in labels)
            row = {"method": m, "qid": qid, "query": query,
                   "P@10": precision_at_k(ranked, labels, K),
                   "NDCG@10": ndcg_at_k(ranked, labels, K),
                   "MRR": reciprocal_rank(ranked, labels)}
            per_query.append(row)
            p.append(row["P@10"]); n.append(row["NDCG@10"]); rr.append(row["MRR"])
        summary.append({"method": m, "name": METHODS[m], "P@10": mean(p),
                        "NDCG@10": mean(n), "MRR": mean(rr), "unjudged_in_top10": unjudged})

    os.makedirs(RESULTS, exist_ok=True)
    for name, rows in (("eval_summary.csv", summary), ("eval_per_query.csv", per_query)):
        with open(os.path.join(RESULTS, name), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    lines = [f"Evaluation on {len(queries)} queries ({sum(len(v) for v in qrels.values())} "
             f"labeled query-course pairs)", "",
             "| Method | P@10 | NDCG@10 | MRR |", "| --- | --- | --- | --- |"]
    for s in summary:
        lines.append(f"| {s['name']} | {s['P@10']:.3f} | {s['NDCG@10']:.3f} | {s['MRR']:.3f} |")
    text = "\n".join(lines)
    with open(os.path.join(RESULTS, "eval_summary.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", nargs="?", default="run", choices=["pool", "run"])
    args = ap.parse_args()
    searcher = CourseSearcher(load_courses(DATA))
    if searcher.dense_error:
        print(f"Embedding methods unavailable: {searcher.dense_error}", file=sys.stderr)
    queries = load_queries()
    if args.step == "pool":
        make_pool(searcher, queries)
    else:
        evaluate(searcher, queries)


if __name__ == "__main__":
    main()
