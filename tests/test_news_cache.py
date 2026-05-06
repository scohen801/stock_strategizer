"""News cache: schema + idempotent insert + per-source dedup + range queries."""
from pathlib import Path

import pytest

from infra.news_cache import NewsCache, NewsItem


@pytest.fixture
def cache(tmp_path: Path):
    return NewsCache(tmp_path / "news.sqlite")


def test_empty_cache_reports_no_data(cache):
    assert cache.has_data("AAPL") is False
    assert cache.tickers() == []
    assert cache.stats()["rows"] == 0


def test_insert_and_query(cache):
    items = [
        NewsItem("AAPL", "2023-01-09", "yfinance", "Apple beats Q1",
                 summary="Strong iPhone sales", url="https://x/1"),
        NewsItem("AAPL", "2023-01-10", "edgar", "Apple files 8-K",
                 summary="Material event", url="https://x/2"),
        NewsItem("MSFT", "2023-01-09", "yfinance", "MSFT Azure growth",
                 summary="Cloud strong", url="https://x/3"),
    ]
    n = cache.upsert_many(items)
    assert n == 3
    assert cache.has_data("AAPL") is True
    assert cache.has_data("MSFT") is True
    assert sorted(cache.tickers()) == ["AAPL", "MSFT"]

    df = cache.query("AAPL", start="2023-01-01", end="2023-01-31")
    assert len(df) == 2
    assert set(df["source"]) == {"yfinance", "edgar"}


def test_dedup_on_reinsert(cache):
    item = NewsItem("AAPL", "2023-01-09", "yfinance", "x", url="https://x/1")
    assert cache.upsert_many([item]) == 1
    assert cache.upsert_many([item, item]) == 0
    assert cache.stats("AAPL")["rows"] == 1


def test_query_range_inclusive(cache):
    items = [
        NewsItem("X", f"2023-0{m}-15", "yfinance", f"news {m}", url=f"https://x/{m}")
        for m in range(1, 7)
    ]
    cache.upsert_many(items)
    df = cache.query("X", start="2023-02-01", end="2023-04-30")
    dates = list(df["date"])
    assert dates == ["2023-02-15", "2023-03-15", "2023-04-15"]


def test_normalization_uppercases_ticker(cache):
    cache.upsert_many([NewsItem("aapl", "2023-01-09", "yfinance", "x")])
    assert cache.has_data("AAPL")
    df = cache.query("aapl")
    assert df.iloc[0]["headline"] == "x"


def test_dropping_blank_headlines(cache):
    cache.upsert_many([
        NewsItem("X", "2023-01-09", "yfinance", "  ", url="u"),  # blank headline → dropped
        NewsItem("X", "2023-01-09", "yfinance", "real", url="u2"),
    ])
    assert cache.stats("X")["rows"] == 1


def test_stats_breakdown(cache):
    cache.upsert_many([
        NewsItem("X", "2023-01-09", "yfinance", "a", url="u1"),
        NewsItem("X", "2023-01-10", "yfinance", "b", url="u2"),
        NewsItem("X", "2023-01-09", "edgar",    "c", url="u3"),
    ])
    s = cache.stats("X")
    assert s["rows"] == 3
    assert s["by_source"] == {"yfinance": 2, "edgar": 1}
    assert s["first_date"] == "2023-01-09"
    assert s["last_date"] == "2023-01-10"


def test_max_per_day(cache):
    cache.upsert_many([
        NewsItem("X", "2023-01-09", "yfinance", f"hl{i}", url=f"u{i}")
        for i in range(8)
    ])
    df = cache.query("X", max_per_day=3)
    # 3 of yfinance on the same day; should keep the first 3.
    assert len(df) == 3
