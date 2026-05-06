"""Run all four scrapers across the demo tickers in one shot.

Usage:
    python -m scrapers.populate_demo_tickers
    python -m scrapers.populate_demo_tickers --tickers AAPL,NVDA --skip gdelt,wikipedia

Each scraper is independent — a failure of one source does not prevent the
others from contributing rows. The shared SQLite cache deduplicates everything.
"""
from __future__ import annotations

import argparse
import sys
import time

from infra.config import get_settings
from infra.news_cache import NewsCache


# ~20 popular demo tickers covering broad sectors. Edit freely.
DEMO_TICKERS: tuple[str, ...] = (
    "AAPL", "MSFT", "NVDA", "TSLA", "GOOG", "META", "AMZN",
    "JPM",  "XOM",  "COIN", "GME",  "SPY",  "QQQ",  "NFLX",
    "AMD",  "INTC", "DIS",  "BAC",  "WMT",  "AVGO",
)

SCRAPERS = ["yfinance", "edgar", "gdelt", "wikipedia"]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", default="",
                        help="Comma-separated ticker list. Defaults to DEMO_TICKERS.")
    parser.add_argument("--skip", default="",
                        help="Comma-separated scraper names to skip "
                             f"(any of {SCRAPERS}).")
    parser.add_argument("--start", default="2022-01-01",
                        help="GDELT/Wikipedia year range start.")
    parser.add_argument("--end", default="2024-01-01",
                        help="GDELT/Wikipedia year range end.")
    args = parser.parse_args(argv[1:])

    tickers = [t.strip().upper() for t in (args.tickers.split(",") if args.tickers else DEMO_TICKERS) if t.strip()]
    skip = {s.strip().lower() for s in args.skip.split(",") if s.strip()}
    settings = get_settings()
    cache = NewsCache(settings.paths.cache_dir / "news.sqlite")

    grand: dict[str, dict] = {}
    print(f"Tickers: {tickers}")
    print(f"Skipping: {sorted(skip) if skip else 'none'}\n")

    if "yfinance" not in skip:
        print("==== yfinance ====")
        from scrapers.scrape_yfinance_news import scrape as scrape_yf
        grand["yfinance"] = scrape_yf(tickers, cache)
        print()
    if "edgar" not in skip:
        print("==== sec edgar ====")
        from scrapers.scrape_sec_edgar import scrape as scrape_edgar
        grand["edgar"] = scrape_edgar(tickers, cache)
        print()
    if "gdelt" not in skip:
        print("==== gdelt ====")
        from scrapers.scrape_gdelt import scrape as scrape_gdelt
        years_start = args.start
        years_end = args.end
        grand["gdelt"] = scrape_gdelt(tickers, cache, years_start, years_end)
        print()
    if "wikipedia" not in skip:
        print("==== wikipedia ====")
        from scrapers.scrape_wikipedia import scrape as scrape_wiki
        years = list(range(int(args.start[:4]), int(args.end[:4]) + 1))
        grand["wikipedia"] = scrape_wiki(tickers, cache, years)
        print()

    print("\n=== summary ===")
    for src, t in grand.items():
        print(f"  {src:<10} submitted={t['submitted']:<6} new={t['new']:<6} errors={t['errors']}")
    print("\nCache stats:")
    s = cache.stats()
    print(f"  total rows: {s['rows']}  range: {s['first_date']} .. {s['last_date']}")
    print(f"  by source : {s['by_source']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
