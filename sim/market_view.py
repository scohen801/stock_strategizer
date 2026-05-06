"""Point-in-time data view. Agents NEVER call data loaders directly; they get a
MarketView whose every accessor clamps to `as_of`. This is the no-future-leakage
chokepoint of the entire project.

The wrapped frame is stored privately. The class exposes only methods that
filter, never the raw frame. Test enforces this.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Optional

import pandas as pd


class FutureDataLeakError(Exception):
    pass


class MarketView:
    __slots__ = ("_prices", "_news_cache", "as_of", "ticker")

    def __init__(
        self,
        prices: pd.DataFrame,
        as_of: date,
        ticker: str,
        news_cache=None,        # infra.news_cache.NewsCache | None
    ) -> None:
        if not isinstance(prices.index, pd.DatetimeIndex):
            raise TypeError("prices must be indexed by DatetimeIndex")
        as_of_ts = pd.Timestamp(as_of)
        # Clamp the stored frame so even private access can't see the future.
        self._prices = prices.loc[prices.index <= as_of_ts].copy()
        self._news_cache = news_cache
        self.as_of = as_of_ts.date() if isinstance(as_of, datetime) else as_of
        self.ticker = ticker.upper()

    def prices(
        self,
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> pd.DataFrame:
        df = self._prices
        if start is not None:
            df = df.loc[df.index >= pd.Timestamp(start)]
        if end is not None:
            end_ts = pd.Timestamp(end)
            if end_ts.date() > self.as_of:
                # Silently clamp — the agent asked for too much, we give what is allowed.
                end_ts = pd.Timestamp(self.as_of)
            df = df.loc[df.index <= end_ts]
        return df.copy()

    def latest_close(self) -> float | None:
        if self._prices.empty:
            return None
        return float(self._prices["close"].iloc[-1])

    def lookback(self, days: int) -> pd.DataFrame:
        """Last `days` rows of price data (calendar days back from as_of, then
        filtered to actual trading days that exist in the frame)."""
        if self._prices.empty:
            return self._prices.copy()
        cutoff = pd.Timestamp(self.as_of) - pd.Timedelta(days=days)
        return self._prices.loc[self._prices.index >= cutoff].copy()

    def sma(self, window: int, column: str = "close") -> float | None:
        if len(self._prices) < window:
            return None
        return float(self._prices[column].iloc[-window:].mean())

    def news(
        self,
        start: Optional[date] = None,
        end: Optional[date] = None,
        max_per_day: int | None = None,
    ) -> pd.DataFrame:
        """Cached news for this view's ticker, clamped to as_of (no leakage).
        Returns an empty DataFrame if no NewsCache was attached or the ticker
        has no rows. Columns: date, source, headline, summary, url."""
        if self._news_cache is None:
            return pd.DataFrame(columns=["date", "source", "headline", "summary", "url"])
        end_clamped = self.as_of if end is None else min(end, self.as_of)
        start_str = start.isoformat() if isinstance(start, date) else start
        end_str = end_clamped.isoformat() if isinstance(end_clamped, date) else end_clamped
        return self._news_cache.query(
            self.ticker, start=start_str, end=end_str, max_per_day=max_per_day,
        )

    def recent_news(self, days_back: int = 14, max_items: int = 8) -> pd.DataFrame:
        """Convenience: news from the last `days_back` calendar days, capped."""
        start = self.as_of - timedelta(days=days_back)
        df = self.news(start=start, end=self.as_of)
        if df.empty:
            return df
        # Keep most recent first; cap.
        return df.sort_values("date", ascending=False).head(max_items).reset_index(drop=True)

    # --- guard rails -------------------------------------------------------

    def __getattr__(self, name: str):
        # Block accidental attribute access to private frame from outside.
        if name == "raw":
            raise FutureDataLeakError(
                "MarketView does not expose its raw frame; use prices()/lookback()."
            )
        raise AttributeError(name)
