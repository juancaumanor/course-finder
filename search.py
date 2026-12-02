"""Search the course catalog from the command line.

Usage:
    python search.py "virtual reality for surgery"
    python search.py "machine learning in healthcare" -m rm3 -k 5
    python search.py "3D graphics and AR" -m all      # compare every method
    python search.py                                  # interactive
Methods: bm25, rm3, dense, hybrid (dense and hybrid need model2vec).
"""

import argparse
import os
import sys
import time

from coursefinder.bm25 import load_courses
from coursefinder.searcher import METHODS, CourseSearcher

DEFAULT_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "data", "courses.jsonl")


def print_results(query, method, results, searcher):
    print(f'\n[{METHODS[method]}] "{query}"')
    if method == "rm3":
        print(f"  expanded with: {', '.join(searcher.expansion(query)[:8])}")
    if not results:
        print("  (no matching courses)")
    for rank, r in enumerate(results, 1):
        print(f"{rank:>2}. {r['id']:<10} {r['title']}  [{r['score']:.3f}]")
        if r["why"]:
            why = r["why"] if len(r["why"]) <= 140 else r["why"][:137] + "..."
            print(f"      why: {why}")


def main():
    ap = argparse.ArgumentParser(description="Course Finder search")
    ap.add_argument("query", nargs="*", help="what you want to learn")
    ap.add_argument("-m", "--method", default="hybrid",
                    choices=list(METHODS) + ["all"])
    ap.add_argument("-k", type=int, default=10, help="number of results")
    ap.add_argument("--data", default=DEFAULT_DATA)
    args = ap.parse_args()

    t0 = time.perf_counter()
    need_dense = args.method in ("dense", "hybrid", "all")
    searcher = CourseSearcher(load_courses(args.data), use_dense=need_dense)
    print(f"Indexed {len(searcher.courses)} courses in "
          f"{time.perf_counter() - t0:.1f}s; methods: {', '.join(searcher.methods)}")
    if searcher.dense_error:
        print(f"  (embedding search off: {searcher.dense_error})", file=sys.stderr)

    methods = searcher.methods if args.method == "all" else [args.method]
    if args.method not in ("all",) and args.method not in searcher.methods:
        methods = ["rm3"]
        print(f"  falling back to {METHODS['rm3']}", file=sys.stderr)

    def run(q):
        for m in methods:
            print_results(q, m, searcher.search(q, m, args.k), searcher)

    if args.query:
        run(" ".join(args.query))
        return
    while True:
        q = input("\nWhat do you want to learn? ").strip()
        if not q:
            break
        run(q)


if __name__ == "__main__":
    main()
