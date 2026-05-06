"""GDELT 2.0 article-list scraper. Best-effort.

GDELT is a global news event database with a free DOC 2.0 API:
    https://api.gdeltproject.org/api/v2/doc/doc?query=&maxrecords=&format=json

Requires no auth; rate-limited but generous. We query in monthly windows so we
can build a back-fill across multi-year demo ranges. Failures on a window are
logged and skipped — never abort the whole scrape.

Usage:
    python -m scrapers.scrape_gdelt AAPL MSFT --start 2022-01-01 --end 2024-01-01
    python -m scrapers.scrape_gdelt --all
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta

from infra.config import get_settings
from infra.news_cache import NewsCache, NewsItem


SOURCE = "gdelt"
ENDPOINT = "https://api.gdeltproject.org/api/v2/doc/doc"


def _months(start: str, end: str):
    """Yield (start_dt, end_dt) one-month windows covering [start, end]."""
    s = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end, "%Y-%m-%d")
    cur = s
    while cur < e:
        # next month, naive (28 days is conservative; we just want overlapping windows)
        nxt = cur + timedelta(days=30)
        nxt = min(nxt, e)
        yield cur, nxt
        cur = nxt


def scrape(
    tickers: list[str],
    cache: NewsCache,
    start: str,
    end: str,
    max_per_window: int = 25,
    sleep_s: float = 0.6,
) -> dict:
    import requests
    totals = {"submitted": 0, "new": 0, "errors": 0}
    for t in tickers:
        for w_start, w_end in _months(start, end):
            params = {
                "query": f'"{t}" OR ${t}',
                "mode": "ArtList",
                "format": "json",
                "maxrecords": str(max_per_window),
                "startdatetime": w_start.strftime("%Y%m%d000000"),
                "enddatetime":   w_end.strftime("%Y%m%d235959"),
                "sort": "DateDesc",
            }
            try:
                r = requests.get(ENDPOINT, params=params, timeout=20)
                r.raise_for_status()
                data = r.json()
            except Exception as e:
                # Empty body or transient — log + move on
                print(f"  [{t}] gdelt {w_start.date()}..{w_end.date()} error: {e}",
                      file=sys.stderr)
                totals["errors"] += 1
                time.sleep(sleep_s)
                continue
            arts = data.get("articles", []) if isinstance(data, dict) else []
            items: list[NewsItem] = []
            for a in arts:
                title = (a.get("title") or "").strip()
                if not title:
                    continue
                seendate = a.get("seendate") or ""
                # GDELT seendate format: 20230607T123000Z -> 2023-06-07
                iso_date = (
                    f"{seendate[0:4]}-{seendate[4:6]}-{seendate[6:8]}"
                    if len(seendate) >= 8 else w_start.strftime("%Y-%m-%d")
                )
                items.append(NewsItem(
                    ticker=t, date=iso_date, source=SOURCE,
                    headline=title,
                    summary=a.get("domain", ""),
                    url=a.get("url", ""),
                ))
            added = cache.upsert_many(items)
            totals["submitted"] += len(items)
            totals["new"] += added
            print(f"  [{t}] gdelt {w_start.date()}..{w_end.date()}: "
                  f"{len(items)} fetched, {added} new")
            time.sleep(sleep_s)
    return totals


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("tickers", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2024-01-01")
    args = parser.parse_args(argv[1:])

    settings = get_settings()
    cache = NewsCache(settings.paths.cache_dir / "news.sqlite")
    tickers = args.tickers
    if args.all or not tickers:
        from scrapers.populate_demo_tickers import DEMO_TICKERS
        tickers = list(DEMO_TICKERS)
    tickers = [t.upper() for t in tickers]
    print(f"Scraping GDELT for {len(tickers)} tickers, "
          f"{args.start}..{args.end}...")
    totals = scrape(tickers, cache, args.start, args.end)
    print(f"\nDone. submitted={totals['submitted']} new={totals['new']} errors={totals['errors']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
