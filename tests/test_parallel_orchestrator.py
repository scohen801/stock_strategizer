"""Multi-agent orchestrator: no cross-talk between agents, deterministic
results, and equity snapshots align with trading days.

Uses stub deterministic strategies so the test runs offline (no LLM).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from infra.config import get_settings
from infra.price_loader import PriceLoader
from orchestrator.backtest import run_multi_backtest
from orchestrator.run_context import RunContext
from sim.market_view import MarketView
from sim.portfolio import Portfolio
from sim.schemas import Action, Decision
from tests.fixtures.synthetic import linear_uptrend


@dataclass
class _AlwaysAction:
    """Tiny deterministic strategy used for testing parallel orchestration."""
    name: str
    action: Action
    size: float = 1.0

    def decide(self, view: MarketView, portfolio: Portfolio) -> Decision:
        if self.action == Action.SELL and portfolio.shares == 0:
            return Decision(action=Action.HOLD, size=0.0, conviction=0.5,
                            rationale="flat — cannot sell")
        if self.action == Action.BUY and portfolio.cash <= 0:
            return Decision(action=Action.HOLD, size=0.0, conviction=0.5,
                            rationale="no cash")
        return Decision(action=self.action, size=self.size, conviction=0.7,
                        rationale=f"{self.name} canned")


def _seed_price_cache(settings, ticker: str, df: pd.DataFrame) -> None:
    """Inject a synthetic price series into the SQLite cache so the orchestrator
    finds it without hitting yfinance."""
    loader = PriceLoader(settings.paths.prices_db)
    import sqlite3
    with sqlite3.connect(loader.db_path) as c:
        c.execute("DELETE FROM prices WHERE ticker=?", (ticker,))
        rows = []
        for idx, r in df.iterrows():
            rows.append((
                ticker,
                pd.Timestamp(idx).strftime("%Y-%m-%d"),
                float(r["open"]), float(r["high"]), float(r["low"]),
                float(r["close"]), float(r["adj_close"]), float(r["volume"]),
            ))
        c.executemany(
            "INSERT INTO prices(ticker,date,open,high,low,close,adj_close,volume) "
            "VALUES (?,?,?,?,?,?,?,?)", rows,
        )


def _make_ctx():
    settings = get_settings()
    return settings, RunContext.create(settings)


def test_five_agents_complete_with_independent_portfolios():
    settings, ctx = _make_ctx()
    try:
        ticker = "TSTPAR"
        df = linear_uptrend(start="2023-01-02", n_days=80,
                            start_price=100.0, daily_step=1.0)
        _seed_price_cache(settings, ticker, df)

        strategies = [
            _AlwaysAction("a_hold",   Action.HOLD, size=0.0),
            _AlwaysAction("a_full",   Action.BUY,  size=1.0),
            _AlwaysAction("a_half",   Action.BUY,  size=0.5),
            _AlwaysAction("a_quarter",Action.BUY,  size=0.25),
            _AlwaysAction("a_sell",   Action.SELL, size=1.0),
        ]
        multi = run_multi_backtest(
            ctx=ctx, ticker=ticker,
            start="2023-01-02", end="2023-04-30",
            starting_capital=10_000.0,
            strategies=strategies, cadence="weekly",
        )
        # All agents represented.
        names = [r.agent for r in multi.results]
        assert sorted(names) == sorted(s.name for s in strategies)

        # Equity curves are non-empty and aligned in length.
        lengths = {len(r.equity_curve) for r in multi.results}
        assert len(lengths) == 1 and lengths.pop() > 0

        # Independence: HOLD-only agent's portfolio is exactly cash.
        hold_r = multi.by_agent()["a_hold"]
        assert hold_r.metrics.num_trades == 0
        assert hold_r.equity_curve[-1].equity == 10_000.0

        # SELL-only agent never bought anything → also flat cash.
        sell_r = multi.by_agent()["a_sell"]
        assert sell_r.metrics.num_trades == 0
        assert sell_r.equity_curve[-1].equity == 10_000.0

        # Full-buy agent must have at least one trade and final equity > capital
        # in a strict uptrend.
        full_r = multi.by_agent()["a_full"]
        assert len(full_r.trades) >= 1
        assert full_r.equity_curve[-1].equity > 10_000.0

        # Larger position size yields strictly larger equity gain in a pure
        # uptrend. (full > half > quarter)
        half_r = multi.by_agent()["a_half"]
        quarter_r = multi.by_agent()["a_quarter"]
        assert full_r.metrics.total_return > half_r.metrics.total_return
        assert half_r.metrics.total_return > quarter_r.metrics.total_return

        # B&H baseline computed and beats every partial-buy agent.
        assert multi.buy_and_hold_metrics is not None
        assert multi.buy_and_hold_metrics.total_return >= full_r.metrics.total_return - 1e-9
    finally:
        ctx.close()


def test_leaderboard_sorted_by_return():
    settings, ctx = _make_ctx()
    try:
        ticker = "TSTLB"
        df = linear_uptrend(n_days=60)
        _seed_price_cache(settings, ticker, df)
        strategies = [
            _AlwaysAction("loser",  Action.HOLD, size=0.0),
            _AlwaysAction("winner", Action.BUY,  size=1.0),
            _AlwaysAction("middle", Action.BUY,  size=0.4),
        ]
        multi = run_multi_backtest(
            ctx=ctx, ticker=ticker,
            start="2023-01-02", end="2023-03-15",
            starting_capital=10_000.0, strategies=strategies,
        )
        leaders = multi.leaderboard()
        names_in_order = [r.agent for r in leaders]
        assert names_in_order == ["winner", "middle", "loser"]
    finally:
        ctx.close()


def test_deterministic_when_strategies_are_pure():
    """Stub strategies are pure functions; two runs with the same inputs must
    produce byte-identical equity curves and trade lists."""
    import json
    settings, ctx1 = _make_ctx()
    settings, ctx2 = _make_ctx()
    try:
        ticker = "TSTDET"
        df = linear_uptrend(n_days=50, start_price=100, daily_step=0.5)
        _seed_price_cache(settings, ticker, df)
        ss = lambda: [
            _AlwaysAction("a", Action.BUY, size=0.3),
            _AlwaysAction("b", Action.BUY, size=0.6),
            _AlwaysAction("c", Action.HOLD, size=0.0),
        ]
        m1 = run_multi_backtest(
            ctx=ctx1, ticker=ticker, start="2023-01-02", end="2023-03-01",
            starting_capital=10_000.0, strategies=ss(),
        )
        m2 = run_multi_backtest(
            ctx=ctx2, ticker=ticker, start="2023-01-02", end="2023-03-01",
            starting_capital=10_000.0, strategies=ss(),
        )
        s1 = json.dumps([r.model_dump(mode="json") for r in m1.results],
                        sort_keys=True, default=str)
        s2 = json.dumps([r.model_dump(mode="json") for r in m2.results],
                        sort_keys=True, default=str)
        assert s1 == s2
    finally:
        ctx1.close(); ctx2.close()


def test_decisions_recorded_per_agent():
    settings, ctx = _make_ctx()
    try:
        ticker = "TSTDEC"
        df = linear_uptrend(n_days=40)
        _seed_price_cache(settings, ticker, df)
        strategies = [
            _AlwaysAction("agent_x", Action.BUY, size=0.5),
            _AlwaysAction("agent_y", Action.HOLD, size=0.0),
        ]
        multi = run_multi_backtest(
            ctx=ctx, ticker=ticker, start="2023-01-02", end="2023-02-28",
            starting_capital=10_000.0, strategies=strategies,
        )
        for r in multi.results:
            assert len(r.decisions) > 0
            assert all(d.sim_date is not None for d in r.decisions)
    finally:
        ctx.close()
