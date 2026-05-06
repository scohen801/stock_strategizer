"""Wikipedia 'Year-in-X' summary scraper. Best-effort — many companies don't
have year pages, in which case this returns 0 rows for that ticker.

Strategy: for each (ticker, year) in the demo range, attempt to fetch the
Wikipedia page for the company and extract any year-section blurb that mentions
the year (rough heuristic). Each extracted blurb becomes a single dated row.

Usage:
    python -m scrapers.scrape_wikipedia AAPL MSFT --years 2022,2023
    python -m scrapers.scrape_wikipedia --all
"""
from __future__ import annotations

import argparse
import re
import sys
import time

from infra.config import get_settings
from infra.news_cache import NewsCache, NewsItem


SOURCE = "wikipedia"

# Hand-tuned mapping; many tickers' Wikipedia titles differ from the ticker.
TICKER_TO_PAGE: dict[str, str] = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft",
    "NVDA": "Nvidia",
    "TSLA": "Tesla, Inc.",
    "GOOG": "Alphabet Inc.",
    "GOOGL": "Alphabet Inc.",
    "META": "Meta Platforms",
    "AMZN": "Amazon (company)",
    "JPM":  "JPMorgan Chase",
    "XOM":  "ExxonMobil",
    "COIN": "Coinbase",
    "GME":  "GameStop",
    "SPY":  "SPDR S&P 500 ETF Trust",
    "QQQ":  "Invesco QQQ",
    "NFLX": "Netflix",
    "AMD":  "Advanced Micro Devices",
    "INTC": "Intel",
    "DIS":  "The Walt Disney Company",
    "BAC":  "Bank of America",
    "WMT":  "Walmart",
}


def _scrape_one(ticker: str, year: int):
    """Yield NewsItem(s) for a (ticker, year) pair using wikipedia-api."""
    import wikipediaapi
    page_title = TICKER_TO_PAGE.get(ticker.upper())
    if not page_title:
        return []
    wiki = wikipediaapi.Wikipedia(
        language="en",
        user_agent="stock_strategizer/0.1 (samcohen801@gmail.com)",
    )
    page = wiki.page(page_title)
    if not page.exists():
        return []
    # Pull paragraphs that mention the year explicitly.
    txt = page.summary + "\n\n" + page.text
    sentences = re.split(r"(?<=[.!?])\s+", txt)
    snippets = [s.strip() for s in sentences if str(year) in s and len(s) > 60]
    snippets = snippets[:5]   # cap
    items = []
    for i, s in enumerate(snippets):
        items.append(NewsItem(
            ticker=ticker.upper(),
            date=f"{year}-06-15",   # synthesize a mid-year date (year granularity only)
            source=SOURCE,
            headline=f"Wikipedia {year} mention: {s[:120]}",
            summary=s,
            url=f"https://en.wikipedia.org/wiki/{page_title.replace(' ', '_')}",
        ))
    return items


def scrape(tickers: list[str], cache: NewsCache, years: list[int],
           sleep_s: float = 0.4) -> dict:
    totals = {"submitted": 0, "new": 0, "errors": 0}
    for t in tickers:
        for y in years:
            try:
                items = _scrape_one(t, y)
            except Exception as e:
                print(f"  [{t}] {y} wikipedia error: {e}", file=sys.stderr)
                totals["errors"] += 1
                time.sleep(sleep_s)
                continue
            added = cache.upsert_many(items)
            totals["submitted"] += len(items)
            totals["new"] += added
            print(f"  [{t}] {y} wikipedia: {len(items)} snippets, {added} new")
            time.sleep(sleep_s)
    return totals


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("tickers", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--years", default="2022,2023")
    args = parser.parse_args(argv[1:])

    settings = get_settings()
    cache = NewsCache(settings.paths.cache_dir / "news.sqlite")
    tickers = args.tickers
    if args.all or not tickers:
        from scrapers.populate_demo_tickers import DEMO_TICKERS
        tickers = list(DEMO_TICKERS)
    tickers = [t.upper() for t in tickers]
    years = [int(y) for y in args.years.split(",") if y.strip()]
    print(f"Scraping Wikipedia for {len(tickers)} tickers across years {years}...")
    totals = scrape(tickers, cache, years)
    print(f"\nDone. submitted={totals['submitted']} new={totals['new']} errors={totals['errors']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
