"""Backtester.

M1: single rule-based strategy.
M2: + LLM-backed strategies via the same Strategy protocol.
M3: + run_multi_backtest — N strategies racing on the same window in parallel.

Loop (per agent):
    for sim_date in trading_days_at_cadence(start, end):
        view = MarketView(prices, as_of=sim_date)
        decision = strategy(view, portfolio_snapshot)
        if there is a next trading day:
            fill_bar = prices.iloc[next_idx]
            executor.apply(decision, portfolio, fill_bar, sim_date, fill_date)
        # after every trading day (not just decision days):
        equity_curve.append(portfolio.snapshot(today, today_close))

The decision cadence (weekly Mondays) is decoupled from the marking cadence
(every trading day). This keeps equity curves smooth even with weekly trading.
In multi mode, all N strategies are called in parallel for the same sim_date.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import Callable, Protocol


# Progress callback signature: (stage, current, total, message)
# Stages: "init", "decisions", "metrics", "judge", "done"
ProgressCallback = Callable[[str, int, int, str], None]


def _noop_progress(*_a, **_kw) -> None:
    pass


def _maybe_news_cache(settings: Settings, log) -> NewsCache | None:
    """Open the news cache only if the SQLite file already exists. Avoids
    creating an empty schema during runs that have no scraped data."""
    path = settings.paths.cache_dir / "news.sqlite"
    if not path.exists():
        return None
    try:
        return NewsCache(path, logger=log)
    except Exception:
        return None

import pandas as pd

from infra.config import Settings
from infra.news_cache import NewsCache
from infra.price_loader import PriceLoader
from orchestrator.run_context import RunContext
from sim.executor import Executor
from sim.market_view import MarketView
from sim.metrics import buy_and_hold_curve, compute_metrics
from sim.portfolio import Portfolio
from sim.schemas import (
    Action, BacktestResult, Decision, DecisionRecord,
    EquitySnapshot, MultiBacktestResult, Trade,
)

# Forward-ref import only for type hints; the actual JudgeAgent is optional.
try:
    from agents.judge import JudgeAgent       # noqa: F401
except Exception:                              # pragma: no cover
    JudgeAgent = None                          # type: ignore


# -- Strategy protocol -------------------------------------------------------

class Strategy(Protocol):
    name: str

    def decide(self, view: MarketView, portfolio: Portfolio) -> Decision: ...


# -- M1: SMA-50 crossover (placeholder until LLM agents arrive in M2) --------

@dataclass
class SMACrossover:
    name: str = "sma_crossover"
    fast: int = 20
    slow: int = 50
    buy_size: float = 1.0    # spend all available cash on a buy signal
    sell_size: float = 1.0   # close the full position on a sell signal

    def decide(self, view: MarketView, portfolio: Portfolio) -> Decision:
        fast = view.sma(self.fast)
        slow = view.sma(self.slow)
        if fast is None or slow is None:
            return Decision(action=Action.HOLD, size=0.0, conviction=0.0,
                            rationale="warmup: not enough data")
        if fast > slow and portfolio.shares == 0:
            return Decision(action=Action.BUY, size=self.buy_size, conviction=0.7,
                            rationale=f"SMA{self.fast}={fast:.2f} > SMA{self.slow}={slow:.2f}")
        if fast < slow and portfolio.shares > 0:
            return Decision(action=Action.SELL, size=self.sell_size, conviction=0.7,
                            rationale=f"SMA{self.fast}={fast:.2f} < SMA{self.slow}={slow:.2f}")
        return Decision(action=Action.HOLD, size=0.0, conviction=0.5,
                        rationale="no crossover signal")


# -- Cadence helpers ---------------------------------------------------------

def decision_dates(trading_days: pd.DatetimeIndex, cadence: str) -> list[pd.Timestamp]:
    if cadence == "daily":
        return list(trading_days)
    if cadence == "weekly":
        # First trading day of each ISO week.
        df = pd.DataFrame({"d": trading_days})
        df["week"] = trading_days.to_period("W")
        firsts = df.groupby("week", as_index=False).first()["d"]
        return list(firsts)
    raise ValueError(f"unknown cadence: {cadence}")


# -- Main backtest -----------------------------------------------------------

def run_backtest(
    ctx: RunContext,
    ticker: str,
    start: str,
    end: str,
    starting_capital: float,
    strategy: Strategy,
    cadence: str | None = None,
    progress: ProgressCallback | None = None,
) -> BacktestResult:
    settings: Settings = ctx.settings
    log = ctx.logger
    cadence = cadence or settings.defaults.cadence
    progress = progress or _noop_progress

    log.event(
        "backtest_start",
        component="orchestrator",
        payload={"ticker": ticker, "start": start, "end": end,
                 "capital": starting_capital, "strategy": strategy.name,
                 "cadence": cadence},
    )

    progress("init", 0, 1, f"Loading prices for {ticker}...")
    loader = PriceLoader(settings.paths.prices_db, logger=log)
    prices = loader.load(ticker, start, end)
    if prices.empty:
        raise ValueError(f"No price data for {ticker} {start}..{end}")

    news_cache = _maybe_news_cache(settings, log)
    has_news = news_cache.has_data(ticker) if news_cache is not None else False

    log.event(
        "data_loaded",
        component="orchestrator",
        payload={"ticker": ticker, "rows": len(prices),
                 "first": str(prices.index[0].date()),
                 "last": str(prices.index[-1].date()),
                 "news_available": has_news},
    )

    portfolio = Portfolio(agent=strategy.name, ticker=ticker, cash=starting_capital)
    executor = Executor(settings.execution, logger=log)
    trading_days = prices.index
    decisions_on = set(d.normalize() for d in decision_dates(trading_days, cadence))

    equity_curve: list[EquitySnapshot] = []
    trades: list[Trade] = []
    decisions: list[DecisionRecord] = []
    n_decisions = sum(1 for d in trading_days if d.normalize() in decisions_on)
    decisions_done = 0

    for i, ts in enumerate(trading_days):
        sim_date: date = ts.date()
        if ts.normalize() in decisions_on:
            view = MarketView(prices, as_of=sim_date, ticker=ticker,
                              news_cache=news_cache if has_news else None)
            decisions_done += 1
            progress("decisions", decisions_done, n_decisions,
                     f"{strategy.name} · {sim_date} · decision {decisions_done}/{n_decisions}")
            decision = strategy.decide(view, portfolio)
            decisions.append(DecisionRecord(sim_date=sim_date, decision=decision))
            log.event(
                "agent_decision_returned",
                component="agent",
                agent=strategy.name,
                sim_date=str(sim_date),
                payload=decision.model_dump(mode="json"),
            )
            # Fill at next trading day's open, if one exists.
            if i + 1 < len(trading_days):
                fill_ts = trading_days[i + 1]
                fill_bar = prices.iloc[i + 1]
                trade = executor.apply(
                    decision, portfolio, fill_bar,
                    decision_date=sim_date,
                    fill_date=fill_ts.date(),
                )
                if trade:
                    trades.append(trade)

        # Mark-to-close every trading day.
        snap = portfolio.snapshot(sim_date, float(prices["close"].iloc[i]))
        equity_curve.append(snap)
        log.event(
            "equity_snapshot",
            component="orchestrator",
            agent=strategy.name,
            sim_date=str(sim_date),
            level="DEBUG",
            payload={"equity": snap.equity, "cash": snap.cash, "shares": snap.shares},
        )

    progress("metrics", 1, 1, "Computing metrics...")
    metrics = compute_metrics(
        equity_curve,
        portfolio.closed_trade_pnls,
        portfolio.closed_trade_holding_days,
        starting_capital=starting_capital,
        trading_days_per_year=settings.defaults.trading_days_per_year,
    )

    bh_curve = buy_and_hold_curve(prices, starting_capital)
    bh_metrics = compute_metrics(
        bh_curve, [], [],
        starting_capital=starting_capital,
        trading_days_per_year=settings.defaults.trading_days_per_year,
    )

    result = BacktestResult(
        agent=strategy.name,
        ticker=ticker,
        start=trading_days[0].date(),
        end=trading_days[-1].date(),
        starting_capital=starting_capital,
        trades=trades,
        equity_curve=equity_curve,
        metrics=metrics,
        buy_and_hold_curve=bh_curve,
        buy_and_hold_metrics=bh_metrics,
        decisions=decisions,
    )

    log.event(
        "backtest_done",
        component="orchestrator",
        payload={"agent": strategy.name, "num_trades": len(trades),
                 "total_return": metrics.total_return, "sharpe": metrics.sharpe,
                 "max_dd": metrics.max_drawdown},
    )
    return result


# -- Multi-agent parallel runner (M3) ---------------------------------------

def run_multi_backtest(
    ctx: RunContext,
    ticker: str,
    start: str,
    end: str,
    starting_capital: float,
    strategies: list[Strategy],
    cadence: str | None = None,
    max_workers: int | None = None,
    progress: ProgressCallback | None = None,
    judge=None,                                # JudgeAgent | None
) -> MultiBacktestResult:
    """Race N strategies on the same window. Within each decision tick,
    all N agents are called in parallel (ThreadPoolExecutor).

    Each agent gets its own Portfolio + Executor + decision/trade history.
    The shared LLMClient (used by LLMAgents) is thread-safe.

    `progress` is called with (stage, current, total, message) at:
      - "init" once when prices load
      - "decisions" after every decision tick
      - "metrics" once at the end
    """
    settings: Settings = ctx.settings
    log = ctx.logger
    cadence = cadence or settings.defaults.cadence
    progress = progress or _noop_progress

    if not strategies:
        raise ValueError("strategies must be non-empty")

    log.event(
        "multi_backtest_start", component="orchestrator",
        payload={"ticker": ticker, "start": start, "end": end,
                 "capital": starting_capital, "cadence": cadence,
                 "agents": [s.name for s in strategies]},
    )

    progress("init", 0, 1, f"Loading prices for {ticker}...")
    loader = PriceLoader(settings.paths.prices_db, logger=log)
    prices = loader.load(ticker, start, end)
    if prices.empty:
        raise ValueError(f"No price data for {ticker} {start}..{end}")

    news_cache = _maybe_news_cache(settings, log)
    has_news = news_cache.has_data(ticker) if news_cache is not None else False

    log.event(
        "data_loaded", component="orchestrator",
        payload={"ticker": ticker, "rows": len(prices),
                 "first": str(prices.index[0].date()),
                 "last": str(prices.index[-1].date()),
                 "news_available": has_news},
    )

    # Per-agent state.
    portfolios: dict[str, Portfolio] = {
        s.name: Portfolio(agent=s.name, ticker=ticker, cash=starting_capital)
        for s in strategies
    }
    equity_curves: dict[str, list[EquitySnapshot]] = {s.name: [] for s in strategies}
    trades_per_agent: dict[str, list[Trade]] = {s.name: [] for s in strategies}
    decisions_per_agent: dict[str, list[DecisionRecord]] = {s.name: [] for s in strategies}

    executor = Executor(settings.execution, logger=log)
    trading_days = prices.index
    decisions_on = set(d.normalize() for d in decision_dates(trading_days, cadence))
    workers = max_workers or len(strategies)
    n_decisions = sum(1 for d in trading_days if d in decisions_on)
    decisions_done = 0

    def _decide_one(strategy: Strategy, view: MarketView) -> tuple[str, Decision]:
        return strategy.name, strategy.decide(view, portfolios[strategy.name])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, ts in enumerate(trading_days):
            sim_date: date = ts.date()
            close_today = float(prices["close"].iloc[i])

            if ts.normalize() in decisions_on:
                decisions_done += 1
                progress("decisions", decisions_done, n_decisions,
                         f"{sim_date} · {len(strategies)} agents deciding "
                         f"({decisions_done}/{n_decisions})")
                view = MarketView(prices, as_of=sim_date, ticker=ticker,
                                  news_cache=news_cache if has_news else None)
                futures = [pool.submit(_decide_one, s, view) for s in strategies]
                for f in futures:
                    name, decision = f.result()
                    decisions_per_agent[name].append(
                        DecisionRecord(sim_date=sim_date, decision=decision)
                    )
                    log.event(
                        "agent_decision_returned",
                        component="agent", agent=name, sim_date=str(sim_date),
                        payload=decision.model_dump(mode="json"),
                    )
                    if i + 1 < len(trading_days):
                        fill_ts = trading_days[i + 1]
                        fill_bar = prices.iloc[i + 1]
                        trade = executor.apply(
                            decision, portfolios[name], fill_bar,
                            decision_date=sim_date, fill_date=fill_ts.date(),
                        )
                        if trade:
                            trades_per_agent[name].append(trade)

            # Mark every portfolio every trading day.
            for name, p in portfolios.items():
                snap = p.snapshot(sim_date, close_today)
                equity_curves[name].append(snap)

    # Build per-agent results.
    progress("metrics", 1, 1, "Computing leaderboard...")
    bh_curve = buy_and_hold_curve(prices, starting_capital)
    bh_metrics = compute_metrics(
        bh_curve, [], [],
        starting_capital=starting_capital,
        trading_days_per_year=settings.defaults.trading_days_per_year,
    )

    results: list[BacktestResult] = []
    for s in strategies:
        name = s.name
        p = portfolios[name]
        metrics = compute_metrics(
            equity_curves[name],
            p.closed_trade_pnls,
            p.closed_trade_holding_days,
            starting_capital=starting_capital,
            trading_days_per_year=settings.defaults.trading_days_per_year,
        )
        results.append(BacktestResult(
            agent=name, ticker=ticker,
            start=trading_days[0].date(),
            end=trading_days[-1].date(),
            starting_capital=starting_capital,
            trades=trades_per_agent[name],
            equity_curve=equity_curves[name],
            metrics=metrics,
            buy_and_hold_curve=[],          # stored once at the multi level
            buy_and_hold_metrics=None,
            decisions=decisions_per_agent[name],
        ))

    if judge is not None:
        for idx, (s, r) in enumerate(zip(strategies, results), start=1):
            persona = getattr(s, "persona", None)
            if persona is None:
                continue   # only LLMAgents have a persona; rule-based strategies skip
            progress("judge", idx, len(strategies),
                     f"Judging {persona.display_name} ({idx}/{len(strategies)})")
            try:
                r.judge_score = judge.score(persona, r)
            except Exception as e:
                log.event("judge_error", component="orchestrator", agent=r.agent,
                          level="WARNING",
                          payload={"type": type(e).__name__, "msg": str(e)})

    multi = MultiBacktestResult(
        ticker=ticker,
        start=trading_days[0].date(),
        end=trading_days[-1].date(),
        starting_capital=starting_capital,
        cadence=cadence,
        results=results,
        buy_and_hold_curve=bh_curve,
        buy_and_hold_metrics=bh_metrics,
    )

    log.event(
        "multi_backtest_done", component="orchestrator",
        payload={
            "leaderboard": [
                {"agent": r.agent,
                 "return": round(r.metrics.total_return, 4),
                 "sharpe": round(r.metrics.sharpe, 3),
                 "max_dd": round(r.metrics.max_drawdown, 4),
                 "trades": r.metrics.num_trades}
                for r in multi.leaderboard()
            ]
        },
    )
    return multi
