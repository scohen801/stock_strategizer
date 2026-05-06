"""Pull recent news headlines from yfinance for a list of tickers.

yfinance's news payload is updated in near-real-time and only goes back a few
days/weeks; this scraper is meant to be run regularly to accumulate a back-fill
over time. Idempotent — duplicate headlines are deduped by the cache.

Usage:
    python -m scrapers.scrape_yfinance_news AAPL MSFT NVDA
    python -m scrapers.scrape_yfinance_news --all   # uses DEMO_TICKERS
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone

from infra.config import get_settings
from infra.news_cache import NewsCache, NewsItem


SOURCE = "yfinance"


def scrape(tickers: list[str], cache: NewsCache, sleep_s: float = 0.3) -> dict:
    import yfinance as yf
    totals = {"submitted": 0, "new": 0, "errors": 0}
    for t in tickers:
        try:
            raw = yf.Ticker(t).news or []
        except Exception as e:
            print(f"  [{t}] yfinance error: {e}", file=sys.stderr)
            totals["errors"] += 1
            time.sleep(sleep_s)
            continue
        items = []
        for n in raw:
            content = n.get("content") if isinstance(n, dict) else None
            # yfinance flattened format
            title = (content or n).get("title") if isinstance(n, dict) else None
            if not title:
                continue
            url = ((content or n).get("canonicalUrl") or {}).get("url") if isinstance((content or n).get("canonicalUrl"), dict) else None
            url = url or (content or n).get("link") or ""
            summary = (content or n).get("summary") or (content or n).get("description") or ""
            ts = (content or n).get("pubDate") or (content or n).get("providerPublishTime")
            iso_date = _ts_to_iso(ts)
            items.append(NewsItem(
                ticker=t, date=iso_date, source=SOURCE,
                headline=title, summary=summary, url=url or "",
            ))
        added = cache.upsert_many(items)
        totals["submitted"] += len(items)
        totals["new"] += added
        print(f"  [{t}] yfinance: {len(items)} fetched, {added} new")
        time.sleep(sleep_s)
    return totals


def _ts_to_iso(ts) -> str:
    if not ts:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
    if isinstance(ts, str):
        # ISO-like, take date portion
        return ts[:10]
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def main(argv: list[str]) -> int:
    settings = get_settings()
    cache = NewsCache(settings.paths.cache_dir / "news.sqlite")
    tickers = argv[1:]
    if not tickers or "--all" in tickers:
        from scrapers.populate_demo_tickers import DEMO_TICKERS
        tickers = list(DEMO_TICKERS)
    tickers = [t.upper() for t in tickers if not t.startswith("--")]
    print(f"Scraping yfinance news for {len(tickers)} tickers...")
    totals = scrape(tickers, cache)
    print(f"\nDone. submitted={totals['submitted']} new={totals['new']} errors={totals['errors']}")
    return 0 if totals["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
