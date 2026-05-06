"""SEC EDGAR filings scraper (8-K, 10-Q, 10-K).

EDGAR is the most reliable of our four sources because it is a structured
government API. The headline/summary comes from filing form type + a short
description; the URL is the primary document.

EDGAR requires a User-Agent. SEC asks that it identify the requester.

Usage:
    python -m scrapers.scrape_sec_edgar AAPL MSFT
    python -m scrapers.scrape_sec_edgar --all
"""
from __future__ import annotations

import json
import sys
import time
from functools import lru_cache

from infra.config import get_settings
from infra.news_cache import NewsCache, NewsItem


SOURCE = "edgar"
USER_AGENT = "stock_strategizer class project (samcohen801@gmail.com)"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
WANTED_FORMS = {"8-K", "10-Q", "10-K", "10-K/A", "10-Q/A", "8-K/A"}
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"


@lru_cache(maxsize=1)
def _ticker_to_cik() -> dict[str, str]:
    import requests
    r = requests.get(TICKERS_URL, headers={"User-Agent": USER_AGENT}, timeout=20)
    r.raise_for_status()
    raw = r.json()
    out: dict[str, str] = {}
    for v in raw.values():
        out[v["ticker"].upper()] = str(v["cik_str"]).zfill(10)
    return out


def scrape(tickers: list[str], cache: NewsCache, sleep_s: float = 0.3) -> dict:
    import requests
    totals = {"submitted": 0, "new": 0, "errors": 0}
    cik_map = _ticker_to_cik()
    for t in tickers:
        cik = cik_map.get(t.upper())
        if not cik:
            print(f"  [{t}] no CIK in EDGAR map, skipping")
            continue
        url = SUBMISSIONS_URL.format(cik=cik)
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            print(f"  [{t}] EDGAR error: {e}", file=sys.stderr)
            totals["errors"] += 1
            time.sleep(sleep_s)
            continue

        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accs = recent.get("accessionNumber", [])
        prims = recent.get("primaryDocument", [])

        items: list[NewsItem] = []
        for form, fdate, acc, prim in zip(forms, dates, accs, prims):
            if form not in WANTED_FORMS:
                continue
            acc_no_dashes = acc.replace("-", "")
            doc_url = (
                f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
                f"{acc_no_dashes}/{prim}"
            )
            headline = f"{t} files {form}"
            summary = (
                f"SEC filing {form} (accession {acc}) for {t} on {fdate}. "
                f"Primary document: {prim}."
            )
            items.append(NewsItem(
                ticker=t, date=fdate, source=SOURCE,
                headline=headline, summary=summary, url=doc_url,
            ))
        added = cache.upsert_many(items)
        totals["submitted"] += len(items)
        totals["new"] += added
        print(f"  [{t}] edgar: {len(items)} filings parsed, {added} new")
        time.sleep(sleep_s)   # EDGAR rate-limit etiquette
    return totals


def main(argv: list[str]) -> int:
    settings = get_settings()
    cache = NewsCache(settings.paths.cache_dir / "news.sqlite")
    tickers = argv[1:]
    if not tickers or "--all" in tickers:
        from scrapers.populate_demo_tickers import DEMO_TICKERS
        tickers = list(DEMO_TICKERS)
    tickers = [t.upper() for t in tickers if not t.startswith("--")]
    print(f"Scraping SEC EDGAR for {len(tickers)} tickers...")
    totals = scrape(tickers, cache)
    print(f"\nDone. submitted={totals['submitted']} new={totals['new']} errors={totals['errors']}")
    return 0 if totals["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
