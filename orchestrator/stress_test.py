"""Stress-test runner.

Runs N strategies across M historical regimes in parallel, producing a
StressTestResult that can be displayed as a robustness heatmap.

Each regime is run with its own PriceLoader call.  Regime results are
completely isolated: each strategy × regime pair gets its own Portfolio.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import yaml

from infra.config import REPO_ROOT, Settings
from infra.price_loader import PriceLoader
from orchestrator.backtest import Strategy, run_backtest, _maybe_news_cache
from orchestrator.run_context import RunContext
from sim.schemas import BacktestResult, Metrics


# ---------------------------------------------------------------------------
# Regime descriptor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Regime:
    name: str
    display: str
    start: str
    end: str
    description: str = ""

    @classmethod
    def load_all(cls) -> list["Regime"]:
        path = REPO_ROOT / "config" / "regimes.yaml"
        raw = yaml.safe_load(path.read_text())
        return [cls(**r) for r in raw["regimes"]]


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class RegimeResult:
    """One strategy's outcome in one regime."""
    agent: str
    regime: str
    result: BacktestResult


@dataclass
class StressTestResult:
    ticker: str
    regimes: list[Regime]
    agents: list[str]
    # keyed by (agent, regime_name)
    cells: dict[tuple[str, str], RegimeResult] = field(default_factory=dict)

    def get(self, agent: str, regime: str) -> BacktestResult | None:
        cell = self.cells.get((agent, regime))
        return cell.result if cell else None

    def metric_matrix(self, metric: str = "sharpe") -> dict[str, dict[str, float | None]]:
        """Return {agent: {regime: value}} for any Metrics field."""
        out: dict[str, dict[str, float | None]] = {}
        for agent in self.agents:
            out[agent] = {}
            for regime in self.regimes:
                r = self.get(agent, regime.name)
                out[agent][regime.name] = (
                    getattr(r.metrics, metric, None) if r else None
                )
        return out


ProgressCallback = Callable[[str, int, int, str], None]


def _noop(*_a, **_kw) -> None:
    pass


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_stress_test(
    ctx: RunContext,
    ticker: str,
    strategies: Sequence[Strategy],
    regimes: list[Regime] | None = None,
    cadence: str | None = None,
    starting_capital: float | None = None,
    max_workers: int = 4,
    progress: ProgressCallback | None = None,
) -> StressTestResult:
    """Run every strategy × every regime; return StressTestResult."""
    settings: Settings = ctx.settings
    log = ctx.logger
    cadence = cadence or settings.defaults.cadence
    capital = starting_capital or settings.defaults.starting_capital
    progress = progress or _noop

    if regimes is None:
        regimes = Regime.load_all()

    agent_names = [s.name for s in strategies]
    result = StressTestResult(
        ticker=ticker,
        regimes=regimes,
        agents=agent_names,
    )

    total = len(strategies) * len(regimes)
    done = 0

    log.event(
        "stress_test_start", component="stress_test",
        payload={"ticker": ticker, "agents": agent_names,
                 "regimes": [r.name for r in regimes], "total_runs": total},
    )
    progress("init", 0, total, f"Starting stress test: {len(strategies)} agents × {len(regimes)} regimes")

    def _run_one(strategy: Strategy, regime: Regime) -> RegimeResult:
        try:
            br = run_backtest(
                ctx=ctx, ticker=ticker,
                start=regime.start, end=regime.end,
                starting_capital=capital,
                strategy=strategy, cadence=cadence,
                progress=_noop,  # suppress per-backtest progress
            )
        except Exception as e:
            log.event(
                "stress_cell_error", component="stress_test",
                agent=strategy.name, level="WARNING",
                payload={"regime": regime.name, "msg": str(e)},
            )
            # Return a zeroed-out result so the matrix still renders.
            from sim.metrics import compute_metrics
            from sim.schemas import EquitySnapshot
            from datetime import date as _date
            try:
                start_d = _date.fromisoformat(regime.start)
                end_d = _date.fromisoformat(regime.end)
            except Exception:
                start_d = end_d = _date.today()
            eq = [EquitySnapshot(agent=strategy.name, date=start_d,
                                 cash=capital, shares=0, price=0, equity=capital)]
            metrics = compute_metrics(eq, [], [], starting_capital=capital)
            br = BacktestResult(
                agent=strategy.name, ticker=ticker,
                start=start_d, end=end_d,
                starting_capital=capital, trades=[], equity_curve=eq,
                metrics=metrics,
            )
        return RegimeResult(agent=strategy.name, regime=regime.name, result=br)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_run_one, s, r): (s, r)
            for s in strategies
            for r in regimes
        }
        for future in as_completed(futures):
            strat, regime = futures[future]
            cell = future.result()
            result.cells[(strat.name, regime.name)] = cell
            done += 1
            progress(
                "runs", done, total,
                f"{strat.name} · {regime.display} ({done}/{total})"
            )

    log.event(
        "stress_test_done", component="stress_test",
        payload={"ticker": ticker, "cells": len(result.cells)},
    )
    return result
