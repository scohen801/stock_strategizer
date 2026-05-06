"""Leakage protection on the news side of MarketView. The same point-in-time
guarantee that protects price data must also protect news rows.
"""
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from infra.news_cache import NewsCache, NewsItem
from sim.market_view import MarketView
from tests.fixtures.synthetic import linear_uptrend


@pytest.fixture
def view_factory(tmp_path: Path):
    """Returns a builder that constructs a MarketView attached to a populated
    cache. The cache contains AAPL news from Jan-Jun 2023."""
    cache = NewsCache(tmp_path / "news.sqlite")
    items = [
        NewsItem("AAPL", f"2023-{m:02d}-15", "yfinance",
                 f"AAPL headline {m}", url=f"https://x/{m}")
        for m in range(1, 7)
    ]
    cache.upsert_many(items)

    df = linear_uptrend(start="2023-01-02", n_days=130, start_price=150.0)

    def build(as_of: date) -> MarketView:
        return MarketView(df, as_of=as_of, ticker="AAPL", news_cache=cache)
    return build


def test_news_clamps_to_as_of(view_factory):
    v = view_factory(date(2023, 3, 20))
    df = v.news()
    assert all(d <= "2023-03-20" for d in df["date"])
    # Should include Jan, Feb, Mar
    assert sorted(df["date"]) == ["2023-01-15", "2023-02-15", "2023-03-15"]


def test_explicit_future_end_silently_clamped(view_factory):
    v = view_factory(date(2023, 3, 20))
    df = v.news(end=date(2023, 12, 31))
    # Even though we asked for the full year, nothing past as_of comes back.
    assert all(d <= "2023-03-20" for d in df["date"])


def test_no_news_when_no_cache_attached():
    df = linear_uptrend(start="2023-01-02", n_days=30)
    v = MarketView(df, as_of=date(2023, 1, 20), ticker="AAPL", news_cache=None)
    out = v.news()
    assert out.empty


def test_recent_news_window(view_factory):
    v = view_factory(date(2023, 5, 16))
    # last 14 days back from May 16 -> May 2; only May 15 row is within window.
    df = v.recent_news(days_back=14, max_items=10)
    assert len(df) == 1
    assert df.iloc[0]["date"] == "2023-05-15"


def test_recent_news_caps_at_max_items(tmp_path: Path):
    cache = NewsCache(tmp_path / "news.sqlite")
    items = [
        NewsItem("X", "2023-06-01", "yfinance", f"hl{i}", url=f"u{i}")
        for i in range(20)
    ]
    cache.upsert_many(items)
    df = linear_uptrend(start="2023-05-01", n_days=60)
    v = MarketView(df, as_of=date(2023, 6, 5), ticker="X", news_cache=cache)
    out = v.recent_news(days_back=14, max_items=4)
    assert len(out) == 4
