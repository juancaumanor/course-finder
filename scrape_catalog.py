"""Download the UIUC course catalog from the public Course Explorer API.

Writes one JSON object per course to data/courses.jsonl:
    {"id": "CS 410", "subject": "CS", "subject_name": "Computer Science",
     "number": "410", "title": "...", "description": "...", "credit_hours": "..."}

Uses ?mode=cascade, so it needs one request per subject (~200 total)
instead of one per course. Standard library only.

Usage:
    python scrape_catalog.py                     # Fall 2026, all subjects
    python scrape_catalog.py --subjects CS ECE   # just a few, for testing
    python scrape_catalog.py --year 2027 --term spring
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

BASE = "https://courses.illinois.edu/cisapp/explorer/catalog"
USER_AGENT = "course-finder-cs410-project/0.1 (student class project)"


def fetch_xml(url, retries=3, delay=1.0):
    """GET a URL and parse it as XML, retrying on transient errors."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return ET.fromstring(resp.read())
        except (urllib.error.URLError, TimeoutError, ET.ParseError) as err:
            if attempt == retries:
                raise
            print(f"  retry {attempt} for {url}: {err}", file=sys.stderr)
            time.sleep(delay * attempt * 2)


def text(elem, tag):
    """Text of a direct child tag, stripped, or '' if missing."""
    child = elem.find(tag)
    return (child.text or "").strip() if child is not None else ""


def list_subjects(year, term):
    root = fetch_xml(f"{BASE}/{year}/{term}.xml")
    return [(s.get("id"), (s.text or "").strip()) for s in root.iter("subject")]


def subject_courses(year, term, subject):
    """All courses in one subject, with descriptions, in a single request."""
    root = fetch_xml(f"{BASE}/{year}/{term}/{subject}.xml?mode=cascade")
    subject_name = text(root, "label")
    courses = []
    for c in root.iter("cascadingCourse"):
        course_id = c.get("id", "")  # e.g. "CS 410"
        courses.append({
            "id": course_id,
            "subject": subject,
            "subject_name": subject_name,
            "number": course_id.split(" ", 1)[-1],
            "title": text(c, "label"),
            "description": text(c, "description"),
            "credit_hours": text(c, "creditHours"),
        })
    return courses


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--year", default="2026")
    ap.add_argument("--term", default="fall")
    ap.add_argument("--subjects", nargs="*", help="only these subject codes")
    ap.add_argument("--out", default=os.path.join("data", "courses.jsonl"))
    ap.add_argument("--sleep", type=float, default=0.5,
                    help="seconds between requests (be polite)")
    args = ap.parse_args()

    subjects = list_subjects(args.year, args.term)
    if args.subjects:
        wanted = {s.upper() for s in args.subjects}
        subjects = [s for s in subjects if s[0] in wanted]
    print(f"{len(subjects)} subjects for {args.term} {args.year}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    seen, total, failed = set(), 0, []
    with open(args.out, "w", encoding="utf-8") as f:
        for i, (code, name) in enumerate(subjects, 1):
            try:
                courses = subject_courses(args.year, args.term, code)
            except Exception as err:  # keep going; report at the end
                print(f"[{i}/{len(subjects)}] {code}: FAILED ({err})")
                failed.append(code)
                continue
            for c in courses:
                if c["id"] in seen:
                    continue
                seen.add(c["id"])
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
            total += len(courses)
            print(f"[{i}/{len(subjects)}] {code} ({name}): {len(courses)} courses")
            time.sleep(args.sleep)

    no_desc = 0
    with open(args.out, encoding="utf-8") as f:
        no_desc = sum(1 for line in f if not json.loads(line)["description"])
    print(f"\nWrote {len(seen)} courses to {args.out} "
          f"({no_desc} without a description)")
    if failed:
        print(f"Failed subjects (re-run with --subjects): {' '.join(failed)}")


if __name__ == "__main__":
    main()
