"""Tiny synthetic price series for deterministic tests."""
from __future__ import annotations

import numpy as np
import pandas as pd


def linear_uptrend(start: str = "2023-01-02", n_days: int = 60,
                   start_price: float = 100.0, daily_step: float = 1.0) -> pd.DataFrame:
    """Strictly monotonic uptrend — handy for asserting BUY-and-hold beats cash."""
    dates = pd.bdate_range(start=start, periods=n_days)
    closes = np.array([start_price + i * daily_step for i in range(n_days)], dtype=float)
    return _frame(dates, closes)


def crash_then_recover(start: str = "2023-01-02", n_days: int = 60,
                       start_price: float = 100.0) -> pd.DataFrame:
    """V-shape: 30 days down, 30 days up. Exercises max-drawdown."""
    dates = pd.bdate_range(start=start, periods=n_days)
    half = n_days // 2
    down = np.linspace(start_price, start_price * 0.5, half)
    up = np.linspace(start_price * 0.5, start_price, n_days - half)
    closes = np.concatenate([down, up])
    return _frame(dates, closes)


def _frame(dates: pd.DatetimeIndex, closes: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "open": closes,
            "high": closes * 1.005,
            "low": closes * 0.995,
            "close": closes,
            "adj_close": closes,
            "volume": np.full(len(closes), 1_000_000.0),
        },
        index=dates,
    )
    df.index.name = "date"
    return df
