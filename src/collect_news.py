"""Downloads pre-match text: every Guardian article tagged Premier League, with full text
and exact timestamps, for the whole period covered by data/raw.

Why all articles and not only "previews": team news (injuries, suspensions, rotation)
appears in previews, press-conference reports and injury stories alike. Matching
articles to fixtures happens later, offline (match_news.py), so one download serves
every experiment.

Leakage: each article keeps BOTH its first publication time and its last-modified time.
Later steps only use an article for a match if it was first published AND last modified
before kickoff, so text edited after the match can never reach the model.

The API key is read from the file .env in the project root:
    GUARDIAN_API_KEY=your-key
Usage:
    python src/collect_news.py           probe one week, then download every month not yet on disk
    python src/collect_news.py --probe   probe only (checks the key and the tag)
Output: data/raw/news/guardian_YYYY-MM.jsonl.gz (one JSON object per article)
"""
import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter
from datetime import date, timedelta

import pandas as pd
import requests

from config import CFG, ROOT
from match_table import load_matches

API_URL = "https://content.guardianapis.com/search"
NEWS_CFG = CFG["news"]
NEWS_DIR = os.path.join(ROOT, *NEWS_CFG["raw_dir"].split("/"))
PAGE_SIZE = 200          # the API maximum
PAUSE_SECONDS = 0.3      # stays far below the 12 calls/second limit


def read_api_key():
    path = os.path.join(ROOT, ".env")
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                key, _, value = line.strip().partition("=")
                if key.strip() == "GUARDIAN_API_KEY" and value.strip():
                    return value.strip().strip('"').strip("'")
    if os.environ.get("GUARDIAN_API_KEY"):
        return os.environ["GUARDIAN_API_KEY"]
    sys.exit("No GUARDIAN_API_KEY found. Create a file named .env in the project folder "
             "containing the line GUARDIAN_API_KEY=your-key")


def fetch_page(session, api_key, start, end, page):
    params = {
        "api-key": api_key, "tag": NEWS_CFG["tag"], "from-date": start.isoformat(),
        "to-date": end.isoformat(), "use-date": "published", "order-by": "oldest",
        "page-size": PAGE_SIZE, "page": page,
        "show-fields": "headline,trailText,bodyText,wordcount,firstPublicationDate,lastModified",
        "show-tags": "keyword,tone,series",
    }
    for attempt in range(5):
        r = session.get(API_URL, params=params, timeout=60)
        if r.status_code in (401, 403):
            sys.exit(f"The Guardian API refused the key (HTTP {r.status_code}). Check the key in .env.")
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        time.sleep(PAUSE_SECONDS)
        return r.json()["response"], r.headers
    raise RuntimeError(f"Guardian API kept failing for {start}..{end} page {page}")


def to_record(item):
    f = item.get("fields", {})
    return {
        "id": item["id"],
        "url": item.get("webUrl"),
        "type": item.get("type"),
        "title": f.get("headline") or item.get("webTitle"),
        "trail": f.get("trailText"),
        "body": f.get("bodyText", ""),
        "wordcount": int(f.get("wordcount") or 0),
        "first_published": f.get("firstPublicationDate") or item.get("webPublicationDate"),
        "last_modified": f.get("lastModified"),
        "web_published": item.get("webPublicationDate"),
        "tags": [t["id"] for t in item.get("tags", [])],
    }


def fetch_range(session, api_key, start, end):
    records, page, pages, headers = [], 1, 1, {}
    while page <= pages:
        resp, headers = fetch_page(session, api_key, start, end, page)
        pages = resp.get("pages", 0)
        records += [to_record(i) for i in resp.get("results", [])]
        page += 1
    return records, headers


def month_ranges(first_day, last_day):
    d = date(first_day.year, first_day.month, 1)
    while d <= last_day:
        nxt = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
        yield max(d, first_day), min(nxt - timedelta(days=1), last_day)
        d = nxt


def probe(session, api_key, matches):
    """Download one busy week and summarise it, to check the key and that the tag returns articles."""
    week_start = (matches["Date"].max() - pd.Timedelta(days=30)).date()
    records, headers = fetch_range(session, api_key, week_start, week_start + timedelta(days=6))
    print(f"Probe {week_start} .. {week_start + timedelta(days=6)}: {len(records)} articles tagged {NEWS_CFG['tag']}")
    for k in ("X-RateLimit-Remaining-day", "X-RateLimit-Limit-day"):
        if k in headers:
            print(f"  {k}: {headers[k]}")
    types = Counter(r["type"] for r in records)
    tones = Counter(t for r in records for t in r["tags"] if t.startswith("tone/"))
    print("  types:", dict(types))
    print("  most common tones:", dict(tones.most_common(8)))
    print("  median words:", int(pd.Series([r["wordcount"] for r in records] or [0]).median()))
    for r in records[:12]:
        print(f"  {r['first_published']}  [{r['type']}] {r['title'][:90]}")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true", help="only download and summarise one week")
    args = parser.parse_args()

    api_key = read_api_key()
    os.makedirs(NEWS_DIR, exist_ok=True)
    matches = load_matches()
    session = requests.Session()

    sample = probe(session, api_key, matches)
    if len(sample) < 20:
        sys.exit("Probe returned fewer than 20 articles; stopping before the full download. "
                 "Check the 'tag' setting under news: in config.yaml.")
    if args.probe:
        return

    first = (matches["Date"].min() - pd.Timedelta(days=NEWS_CFG["days_before_first_match"])).date()
    last = matches["Date"].max().date()
    total, skipped = 0, 0
    for start, end in month_ranges(first, last):
        path = os.path.join(NEWS_DIR, f"guardian_{start:%Y-%m}.jsonl.gz")
        if os.path.exists(path):
            skipped += 1
            continue
        records, headers = fetch_range(session, api_key, start, end)
        tmp = path + ".part"
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
        total += len(records)
        left = headers.get("X-RateLimit-Remaining-day", "?")
        print(f"  {start:%Y-%m}: {len(records):5d} articles  (API calls left today: {left})")
    print(f"Done: {total} new articles saved to {NEWS_DIR} ({skipped} months were already on disk).")


if __name__ == "__main__":
    main()
