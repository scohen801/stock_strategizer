from datetime import date, timedelta

import pytest

from sim.metrics import compute_metrics
from sim.schemas import EquitySnapshot


def _curve(values: list[float]) -> list[EquitySnapshot]:
    base = date(2023, 1, 2)
    return [
        EquitySnapshot(agent="t", date=base + timedelta(days=i),
                       cash=v, shares=0.0, price=1.0, equity=v)
        for i, v in enumerate(values)
    ]


def test_total_return_basic():
    m = compute_metrics(_curve([1000, 1100, 1200]), [], [], starting_capital=1000.0)
    assert m.total_return == pytest.approx(0.20)


def test_max_drawdown_v_shape():
    m = compute_metrics(_curve([1000, 1500, 750, 1200]), [], [], starting_capital=1000.0)
    # peak 1500 -> trough 750 = -50%
    assert m.max_drawdown == pytest.approx(-0.5)


def test_sharpe_zero_when_constant():
    m = compute_metrics(_curve([1000] * 30), [], [], starting_capital=1000.0)
    assert m.sharpe == 0.0
    assert m.volatility == 0.0


def test_win_rate_and_avg_holding():
    m = compute_metrics(
        _curve([1000, 1100]),
        closed_trade_pnls=[100.0, -50.0, 25.0, -10.0],
        closed_trade_holding_days=[10, 20, 30, 40],
        starting_capital=1000.0,
    )
    assert m.win_rate == pytest.approx(0.5)
    assert m.avg_holding_days == pytest.approx(25.0)
    assert m.num_trades == 4


def test_empty_curve_safe():
    m = compute_metrics([], [], [], starting_capital=1000.0)
    assert m.total_return == 0.0
    assert m.num_trades == 0
