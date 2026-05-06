"""Read/write API for the cached news SQLite store.

Schema:
    news(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker TEXT, date TEXT (YYYY-MM-DD), source TEXT,
        headline TEXT, summary TEXT, url TEXT,
        fetched_at TEXT,
        UNIQUE(ticker, date, source, url)         -- dedup key
    )

Sources are conventionally one of: yfinance | edgar | gdelt | wikipedia.

Runtime path uses only the read methods (`query`, `has_data`, `tickers`,
`stats`); the write API (`upsert_many`) is exclusively for the offline scrapers.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from infra.logger import RunLogger


_SCHEMA = """
CREATE TABLE IF NOT EXISTS news (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    date TEXT NOT NULL,                  -- YYYY-MM-DD, in news event timezone
    source TEXT NOT NULL,                -- yfinance | edgar | gdelt | wikipedia
    headline TEXT NOT NULL,
    summary TEXT,
    url TEXT,
    fetched_at TEXT NOT NULL,
    UNIQUE(ticker, date, source, url)
);
CREATE INDEX IF NOT EXISTS idx_news_ticker_date ON news(ticker, date);
CREATE INDEX IF NOT EXISTS idx_news_source ON news(source);
"""


@dataclass
class NewsItem:
    ticker: str
    date: str           # YYYY-MM-DD
    source: str
    headline: str
    summary: str = ""
    url: str = ""

    def normalized(self) -> "NewsItem":
        return NewsItem(
            ticker=self.ticker.upper().strip(),
            date=self.date.strip()[:10],
            source=self.source.strip().lower(),
            headline=(self.headline or "").strip()[:500],
            summary=(self.summary or "").strip()[:2000],
            url=(self.url or "").strip()[:500],
        )


class NewsCache:
    def __init__(self, db_path: Path, logger: RunLogger | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _log(self, event: str, **kwargs) -> None:
        if self.logger:
            self.logger.event(event, component="news_cache", **kwargs)

    # -- write API (scrapers only) -----------------------------------------

    def upsert_many(self, items: Iterable[NewsItem]) -> int:
        """Insert items, ignoring duplicates by (ticker, date, source, url).
        Returns the number of NEW rows inserted."""
        rows = []
        now = datetime.now(timezone.utc).isoformat()
        for it in items:
            n = it.normalized()
            if not n.headline or not n.date or not n.source:
                continue
            rows.append((n.ticker, n.date, n.source, n.headline,
                         n.summary, n.url, now))
        if not rows:
            return 0
        with self._conn() as c:
            before = c.execute("SELECT COUNT(*) FROM news").fetchone()[0]
            c.executemany(
                "INSERT OR IGNORE INTO news"
                "(ticker, date, source, headline, summary, url, fetched_at)"
                " VALUES (?,?,?,?,?,?,?)",
                rows,
            )
            after = c.execute("SELECT COUNT(*) FROM news").fetchone()[0]
        added = after - before
        self._log("news_upsert", payload={"submitted": len(rows), "new": added})
        return added

    # -- read API (runtime + UI) -------------------------------------------

    def has_data(self, ticker: str) -> bool:
        with self._conn() as c:
            row = c.execute(
                "SELECT 1 FROM news WHERE ticker=? LIMIT 1", (ticker.upper(),),
            ).fetchone()
        return row is not None

    def tickers(self) -> list[str]:
        with self._conn() as c:
            return [r[0] for r in c.execute(
                "SELECT DISTINCT ticker FROM news ORDER BY ticker"
            ).fetchall()]

    def stats(self, ticker: str | None = None) -> dict:
        with self._conn() as c:
            if ticker:
                row = c.execute(
                    "SELECT COUNT(*), MIN(date), MAX(date) FROM news WHERE ticker=?",
                    (ticker.upper(),),
                ).fetchone()
                src = dict(c.execute(
                    "SELECT source, COUNT(*) FROM news WHERE ticker=? GROUP BY source",
                    (ticker.upper(),),
                ).fetchall())
            else:
                row = c.execute(
                    "SELECT COUNT(*), MIN(date), MAX(date) FROM news"
                ).fetchone()
                src = dict(c.execute(
                    "SELECT source, COUNT(*) FROM news GROUP BY source"
                ).fetchall())
        return {
            "rows": row[0] or 0,
            "first_date": row[1],
            "last_date": row[2],
            "by_source": src,
        }

    def query(
        self,
        ticker: str,
        start: str | None = None,
        end: str | None = None,
        max_per_day: int | None = None,
    ) -> pd.DataFrame:
        """Return news for ticker in [start, end] (both YYYY-MM-DD, inclusive).
        If max_per_day is set, keep at most that many rows per (date, source)."""
        sql = ("SELECT date, source, headline, summary, url FROM news "
               "WHERE ticker=?")
        args: list = [ticker.upper()]
        if start:
            sql += " AND date >= ?"
            args.append(start)
        if end:
            sql += " AND date <= ?"
            args.append(end)
        sql += " ORDER BY date ASC, source ASC, id ASC"
        with self._conn() as c:
            df = pd.read_sql_query(sql, c, params=args)
        if df.empty:
            return df
        if max_per_day is not None and max_per_day > 0:
            df = df.groupby(["date", "source"], as_index=False, group_keys=False).head(max_per_day)
        return df.reset_index(drop=True)
