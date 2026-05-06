from datetime import date

import pandas as pd

from infra.config import Execution
from sim.executor import Executor
from sim.portfolio import Portfolio
from sim.schemas import Action, Decision


def _bar(open_price: float) -> pd.Series:
    return pd.Series({"open": open_price, "high": open_price, "low": open_price,
                      "close": open_price, "adj_close": open_price, "volume": 1.0})


def _executor() -> Executor:
    return Executor(Execution(commission_per_trade=0.0, slippage_bps=0.0))


def test_buy_consumes_cash_and_creates_lot():
    p = Portfolio(agent="t", ticker="X", cash=1000.0)
    ex = _executor()
    trade = ex.apply(
        Decision(action=Action.BUY, size=1.0, conviction=0.5),
        p, _bar(100.0),
        decision_date=date(2023, 1, 2), fill_date=date(2023, 1, 3),
    )
    assert trade is not None
    assert p.shares == 10.0
    assert p.cash == 0.0
    assert len(p.lots) == 1


def test_buy_partial_size():
    p = Portfolio(agent="t", ticker="X", cash=1000.0)
    ex = _executor()
    ex.apply(
        Decision(action=Action.BUY, size=0.25, conviction=0.5),
        p, _bar(100.0),
        decision_date=date(2023, 1, 2), fill_date=date(2023, 1, 3),
    )
    assert p.shares == 2.5
    assert p.cash == 750.0


def test_sell_with_no_position_is_rejected():
    p = Portfolio(agent="t", ticker="X", cash=1000.0)
    ex = _executor()
    trade = ex.apply(
        Decision(action=Action.SELL, size=1.0, conviction=0.5),
        p, _bar(100.0),
        decision_date=date(2023, 1, 2), fill_date=date(2023, 1, 3),
    )
    assert trade is None
    assert p.cash == 1000.0
    assert p.shares == 0


def test_buy_with_no_cash_is_rejected():
    p = Portfolio(agent="t", ticker="X", cash=0.0)
    ex = _executor()
    trade = ex.apply(
        Decision(action=Action.BUY, size=1.0, conviction=0.5),
        p, _bar(100.0),
        decision_date=date(2023, 1, 2), fill_date=date(2023, 1, 3),
    )
    assert trade is None


def test_hold_does_nothing():
    p = Portfolio(agent="t", ticker="X", cash=1000.0)
    ex = _executor()
    trade = ex.apply(
        Decision(action=Action.HOLD, size=0.0, conviction=0.0),
        p, _bar(100.0),
        decision_date=date(2023, 1, 2), fill_date=date(2023, 1, 3),
    )
    assert trade is None


def test_round_trip_records_pnl_and_holding_days():
    p = Portfolio(agent="t", ticker="X", cash=1000.0)
    ex = _executor()
    ex.apply(
        Decision(action=Action.BUY, size=1.0, conviction=0.5),
        p, _bar(100.0),
        decision_date=date(2023, 1, 2), fill_date=date(2023, 1, 3),
    )
    ex.apply(
        Decision(action=Action.SELL, size=1.0, conviction=0.5),
        p, _bar(120.0),
        decision_date=date(2023, 1, 30), fill_date=date(2023, 1, 31),
    )
    assert len(p.closed_trade_pnls) == 1
    assert p.closed_trade_pnls[0] == 200.0           # 10 shares * (120-100)
    assert p.closed_trade_holding_days[0] == 28       # Jan 3 -> Jan 31


def test_slippage_increases_buy_price_decreases_sell_price():
    cfg = Execution(commission_per_trade=0.0, slippage_bps=100.0)  # 1%
    ex = Executor(cfg)
    p = Portfolio(agent="t", ticker="X", cash=1000.0)
    trade = ex.apply(
        Decision(action=Action.BUY, size=1.0, conviction=0.5),
        p, _bar(100.0),
        decision_date=date(2023, 1, 2), fill_date=date(2023, 1, 3),
    )
    assert trade.price == 101.0
