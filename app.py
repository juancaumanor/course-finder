"""Course Finder web page: a local server using only the standard library.

    python app.py                 # then open http://127.0.0.1:8000
    python app.py --port 8080
    python app.py --no-dense      # BM25 and RM3 only (skips the embedding model)

Endpoints:
    GET /                          the search page (static/index.html)
    GET /api/methods               available methods and the default
    GET /api/search?q=...&method=hybrid&k=10
"""

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from coursefinder.bm25 import load_courses
from coursefinder.searcher import METHODS, CourseSearcher

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "courses.jsonl")
PAGE = os.path.join(HERE, "static", "index.html")
MAX_K = 50
SEARCHER = None  # set in main()


def default_method():
    return "hybrid" if "hybrid" in SEARCHER.methods else "rm3"


def search_payload(params):
    query = (params.get("q") or [""])[0].strip()[:300]
    method = (params.get("method") or [default_method()])[0]
    try:
        k = max(1, min(MAX_K, int((params.get("k") or ["10"])[0])))
    except ValueError:
        k = 10
    if method not in SEARCHER.methods:
        return 400, {"error": f"unknown or unavailable method: {method}",
                     "methods": SEARCHER.methods}
    if not query:
        return 200, {"query": "", "method": method, "results": []}
    t0 = time.perf_counter()
    results = SEARCHER.search(query, method, k)
    payload = {
        "query": query, "method": method, "method_name": METHODS[method],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "results": [{key: r[key] for key in (
            "id", "title", "subject_name", "credit_hours", "description",
            "score", "why", "why_marked", "url")} for r in results],
    }
    if method == "rm3":
        payload["expansion"] = SEARCHER.expansion(query)[:8]
    return 200, payload


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body, content_type):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status, obj):
        self._send(status, json.dumps(obj, ensure_ascii=False), "application/json; charset=utf-8")

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            with open(PAGE, "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif url.path == "/api/methods":
            self._json(200, {
                "methods": [{"id": m, "name": METHODS[m]} for m in SEARCHER.methods],
                "default": default_method(),
                "courses": len(SEARCHER.courses),
                "dense_error": SEARCHER.dense_error,
            })
        elif url.path == "/api/search":
            self._json(*search_payload(parse_qs(url.query)))
        else:
            self._json(404, {"error": "not found"})

    def log_message(self, fmt, *args):  # quieter console
        if "/api/search" in (args[0] if args else ""):
            sys.stderr.write(f"  {args[0]}\n")


def main():
    global SEARCHER
    ap = argparse.ArgumentParser(description="Course Finder web page")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-dense", action="store_true",
                    help="skip the embedding model (BM25 and RM3 only)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    SEARCHER = CourseSearcher(load_courses(DATA), use_dense=not args.no_dense)
    print(f"Indexed {len(SEARCHER.courses)} courses in {time.perf_counter() - t0:.1f}s; "
          f"methods: {', '.join(SEARCHER.methods)}")
    if SEARCHER.dense_error:
        print(f"Embedding search off ({SEARCHER.dense_error}). "
              f"Install it with: pip install -r requirements.txt")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Course Finder running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
