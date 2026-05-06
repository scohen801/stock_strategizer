"""yfinance OHLCV loader with SQLite cache.

Cache schema:
    prices(ticker TEXT, date TEXT, open REAL, high REAL, low REAL,
           close REAL, adj_close REAL, volume REAL,
           PRIMARY KEY (ticker, date))

Returns a DataFrame indexed by date (datetime64[ns]) with columns
['open','high','low','close','adj_close','volume'].

NaN bars are dropped and logged.
"""
from __future__ import annotations

import sqlite3
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from infra.logger import RunLogger


_SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    ticker TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL, adj_close REAL, volume REAL,
    PRIMARY KEY (ticker, date)
);
CREATE INDEX IF NOT EXISTS idx_prices_ticker_date ON prices(ticker, date);
"""

_COLS = ["open", "high", "low", "close", "adj_close", "volume"]


class PriceLoader:
    def __init__(self, db_path: Path, logger: RunLogger | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._logger = logger
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _log(self, event: str, **kwargs) -> None:
        if self._logger:
            self._logger.event(event, component="price_loader", **kwargs)

    def load(
        self,
        ticker: str,
        start: str | date,
        end: str | date,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        ticker = ticker.upper()
        start_s = _to_iso(start)
        end_s = _to_iso(end)
        if force_refresh or not self._has_full_range(ticker, start_s, end_s):
            self._fetch_and_cache(ticker, start_s, end_s)
        return self._read_range(ticker, start_s, end_s)

    def _has_full_range(self, ticker: str, start_s: str, end_s: str) -> bool:
        with self._conn() as c:
            row = c.execute(
                "SELECT MIN(date), MAX(date), COUNT(*) FROM prices WHERE ticker=?",
                (ticker,),
            ).fetchone()
        if not row or row[2] == 0:
            return False
        cached_min, cached_max, _ = row
        return cached_min <= start_s and cached_max >= end_s

    def _fetch_and_cache(self, ticker: str, start_s: str, end_s: str) -> None:
        import yfinance as yf

        self._log("data_fetch_start", payload={"ticker": ticker, "start": start_s, "end": end_s})
        # yfinance end is exclusive; pad by 1 day so end_s is included.
        end_pad = (pd.to_datetime(end_s) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        df = yf.download(
            ticker,
            start=start_s,
            end=end_pad,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        if df is None or df.empty:
            self._log("data_fetch_empty", level="WARNING", payload={"ticker": ticker})
            return
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [str(c[0]).lower().replace(" ", "_") for c in df.columns]
        else:
            df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
        df = df.rename(columns={"adj_close": "adj_close"})
        for col in _COLS:
            if col not in df.columns:
                df[col] = None
        df = df[_COLS]
        before = len(df)
        df = df.dropna(subset=["close"])
        dropped = before - len(df)
        if dropped:
            self._log("data_dropped_nan", level="WARNING", payload={"ticker": ticker, "dropped": dropped})

        rows: list[tuple] = []
        for idx, r in df.iterrows():
            rows.append(
                (
                    ticker,
                    pd.Timestamp(idx).strftime("%Y-%m-%d"),
                    _safe(r["open"]),
                    _safe(r["high"]),
                    _safe(r["low"]),
                    _safe(r["close"]),
                    _safe(r["adj_close"]),
                    _safe(r["volume"]),
                )
            )
        with self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO prices(ticker,date,open,high,low,close,adj_close,volume) "
                "VALUES (?,?,?,?,?,?,?,?)",
                rows,
            )
        self._log("data_fetch_done", payload={"ticker": ticker, "rows": len(rows)})

    def _read_range(self, ticker: str, start_s: str, end_s: str) -> pd.DataFrame:
        with self._conn() as c:
            df = pd.read_sql_query(
                "SELECT date, open, high, low, close, adj_close, volume "
                "FROM prices WHERE ticker=? AND date>=? AND date<=? ORDER BY date",
                c,
                params=(ticker, start_s, end_s),
            )
        if df.empty:
            return df
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        return df


def _to_iso(d: str | date) -> str:
    if isinstance(d, str):
        return d
    if isinstance(d, datetime):
        return d.strftime("%Y-%m-%d")
    return d.isoformat()


def _safe(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return f
