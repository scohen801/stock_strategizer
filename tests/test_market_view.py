"""Leakage is the single most important property in this project.
If any of these tests fail, the entire backtest is invalid."""
from datetime import date

import pandas as pd
import pytest

from sim.market_view import FutureDataLeakError, MarketView
from tests.fixtures.synthetic import linear_uptrend


def test_prices_clamps_to_as_of():
    df = linear_uptrend(n_days=60)
    as_of = df.index[20].date()
    view = MarketView(df, as_of=as_of, ticker="TEST")
    out = view.prices()
    assert out.index.max().date() <= as_of


def test_prices_with_explicit_end_in_future_silently_clamps():
    df = linear_uptrend(n_days=60)
    as_of = df.index[20].date()
    view = MarketView(df, as_of=as_of, ticker="TEST")
    far_future = df.index[59].date()
    out = view.prices(end=far_future)
    assert out.index.max().date() <= as_of


def test_lookback_never_exceeds_as_of():
    df = linear_uptrend(n_days=60)
    as_of = df.index[10].date()
    view = MarketView(df, as_of=as_of, ticker="TEST")
    out = view.lookback(days=365)
    assert out.index.max().date() <= as_of
    # And starts at or after the very first available date.
    assert out.index.min().date() >= df.index[0].date()


def test_sma_uses_only_past_data():
    df = linear_uptrend(n_days=60, start_price=100.0, daily_step=1.0)
    # at as_of=index 9, prices are 100..109; SMA-5 should be mean(105..109)=107
    as_of = df.index[9].date()
    view = MarketView(df, as_of=as_of, ticker="TEST")
    assert view.sma(5) == pytest.approx(107.0)


def test_raw_attribute_blocked():
    df = linear_uptrend(n_days=10)
    view = MarketView(df, as_of=df.index[5].date(), ticker="TEST")
    with pytest.raises(FutureDataLeakError):
        _ = view.raw  # noqa: F841


def test_rejects_non_datetime_index():
    df = linear_uptrend(n_days=10).reset_index(drop=True)
    with pytest.raises(TypeError):
        MarketView(df, as_of=date(2023, 1, 5), ticker="TEST")


def test_random_as_of_never_leaks():
    """Fuzz: 50 random as_of points; max returned date never exceeds as_of."""
    import random
    df = linear_uptrend(n_days=100)
    rng = random.Random(42)
    for _ in range(50):
        idx = rng.randint(0, len(df) - 1)
        as_of = df.index[idx].date()
        view = MarketView(df, as_of=as_of, ticker="TEST")
        out = view.prices(end=df.index[-1].date())
        if not out.empty:
            assert out.index.max().date() <= as_of
