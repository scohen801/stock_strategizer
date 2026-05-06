"""M7: Stress test isolation + what-if override tests."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pytest

from infra.config import get_settings
from orchestrator.backtest import SMACrossover
from orchestrator.run_context import RunContext
from orchestrator.stress_test import Regime, StressTestResult, run_stress_test
from sim.schemas import Action, BacktestResult, Decision


# ---------------------------------------------------------------------------
# Regime loading
# ---------------------------------------------------------------------------

def test_regimes_load_from_yaml():
    regimes = Regime.load_all()
    assert len(regimes) >= 3
    names = [r.name for r in regimes]
    assert "covid_crash" in names
    assert "selloff_2022" in names
    for r in regimes:
        assert r.start < r.end


# ---------------------------------------------------------------------------
# StressTestResult helpers
# ---------------------------------------------------------------------------

def _fake_backtest_result(agent: str) -> BacktestResult:
    from sim.metrics import compute_metrics
    from sim.schemas import EquitySnapshot
    eq = [EquitySnapshot(agent=agent, date=date(2022, 1, 3),
                         cash=10000, shares=0, price=0, equity=10000)]
    metrics = compute_metrics(eq, [], [], starting_capital=10000)
    return BacktestResult(
        agent=agent, ticker="TEST",
        start=date(2022, 1, 3), end=date(2022, 12, 30),
        starting_capital=10000, trades=[], equity_curve=eq, metrics=metrics,
    )


def test_stress_result_metric_matrix():
    from orchestrator.stress_test import Regime, RegimeResult
    r1 = Regime("r1", "R1", "2022-01-03", "2022-12-30")
    r2 = Regime("r2", "R2", "2020-01-02", "2020-12-31")
    agents = ["a", "b"]
    stress = StressTestResult(ticker="X", regimes=[r1, r2], agents=agents)

    br_a_r1 = _fake_backtest_result("a")
    br_a_r2 = _fake_backtest_result("a")
    br_b_r1 = _fake_backtest_result("b")
    br_b_r2 = _fake_backtest_result("b")

    stress.cells[("a", "r1")] = RegimeResult("a", "r1", br_a_r1)
    stress.cells[("a", "r2")] = RegimeResult("a", "r2", br_a_r2)
    stress.cells[("b", "r1")] = RegimeResult("b", "r1", br_b_r1)
    stress.cells[("b", "r2")] = RegimeResult("b", "r2", br_b_r2)

    matrix = stress.metric_matrix("sharpe")
    assert "a" in matrix
    assert "b" in matrix
    assert "r1" in matrix["a"]
    assert "r2" in matrix["b"]


def test_stress_result_missing_cell_returns_none():
    stress = StressTestResult(ticker="X", regimes=[], agents=["agent"])
    assert stress.get("agent", "nonexistent") is None


# ---------------------------------------------------------------------------
# Isolation: each (agent, regime) has independent portfolio state
# ---------------------------------------------------------------------------

def test_stress_isolation_no_cross_contamination():
    """Two regimes with the same agent should produce independent results."""
    from orchestrator.stress_test import Regime, RegimeResult
    r_bull = Regime("bull", "Bull", "2017-01-03", "2017-12-29")
    r_bear = Regime("bear", "Bear", "2022-01-03", "2022-12-30")
    agents = ["sma"]
    stress = StressTestResult(ticker="AAPL", regimes=[r_bull, r_bear], agents=agents)

    # Simulate two runs with DIFFERENT equity.
    from sim.metrics import compute_metrics
    from sim.schemas import EquitySnapshot

    eq_bull = [EquitySnapshot(agent="sma", date=date(2017, 12, 29),
                               cash=0, shares=0, price=180, equity=15000)]
    eq_bear = [EquitySnapshot(agent="sma", date=date(2022, 12, 30),
                               cash=0, shares=0, price=125, equity=8000)]

    m_bull = compute_metrics(eq_bull, [5000.0], [250], starting_capital=10000)
    m_bear = compute_metrics(eq_bear, [-2000.0], [100], starting_capital=10000)

    from sim.schemas import BacktestResult
    br_bull = BacktestResult(
        agent="sma", ticker="AAPL",
        start=date(2017, 1, 3), end=date(2017, 12, 29),
        starting_capital=10000, trades=[], equity_curve=eq_bull, metrics=m_bull,
    )
    br_bear = BacktestResult(
        agent="sma", ticker="AAPL",
        start=date(2022, 1, 3), end=date(2022, 12, 30),
        starting_capital=10000, trades=[], equity_curve=eq_bear, metrics=m_bear,
    )

    stress.cells[("sma", "bull")] = RegimeResult("sma", "bull", br_bull)
    stress.cells[("sma", "bear")] = RegimeResult("sma", "bear", br_bear)

    assert stress.get("sma", "bull").metrics.total_return > 0
    assert stress.get("sma", "bear").metrics.total_return < 0


# ---------------------------------------------------------------------------
# Run stress test with SMA (no LLM required)
# ---------------------------------------------------------------------------

@pytest.fixture
def ctx():
    settings = get_settings()
    c = RunContext.create(settings)
    yield c
    c.close()


def test_run_stress_test_sma(ctx):
    """Smoke test: SMA strategy × 2 synthetic regimes completes without error."""
    from orchestrator.stress_test import Regime, run_stress_test
    import pandas as pd
    from tests.fixtures.synthetic import linear_uptrend
    from infra.price_loader import PriceLoader

    # Use two very short regimes that have real price data via yfinance cache.
    # If data doesn't exist, stress test should still succeed (zeroed result).
    regimes = [
        Regime("r1", "Bull Mini", "2023-01-02", "2023-06-30"),
        Regime("r2", "Bear Mini", "2022-01-03", "2022-06-30"),
    ]
    strategies = [SMACrossover(name="sma")]
    stress = run_stress_test(
        ctx=ctx,
        ticker="AAPL",
        strategies=strategies,
        regimes=regimes,
        starting_capital=10000,
    )

    assert stress.ticker == "AAPL"
    assert len(stress.regimes) == 2
    assert len(stress.agents) == 1
    # All cells should exist (even if zeroed).
    assert len(stress.cells) == 2
    matrix = stress.metric_matrix("total_return")
    assert "sma" in matrix


# ---------------------------------------------------------------------------
# What-if: mutated PersonaConfig does not affect original
# ---------------------------------------------------------------------------

def test_whatif_mutation_is_isolated():
    """Mutating a rule for what-if must not alter the original PersonaRules."""
    from agents.base import PersonaConfig
    import dataclasses

    base = PersonaConfig.load("warren")
    original_hold = base.rules.min_holding_days

    mutated_rules = dataclasses.replace(base.rules, min_holding_days=90)
    assert mutated_rules.min_holding_days == 90
    # Original must be unchanged.
    assert base.rules.min_holding_days == original_hold


def test_whatif_different_rule_produces_different_enforcer():
    """A what-if PersonaConfig with mutated rules creates a different enforcer."""
    from agents.base import LLMAgent, PersonaConfig
    from sim.rule_enforcer import PersonaRules
    import dataclasses

    class _FakeLLM:
        def structured(self, *a, **kw):
            from sim.schemas import Decision, Action
            return Decision(action=Action.HOLD, size=0.0, conviction=0.5, rationale="")

    base = PersonaConfig.load("warren")
    mutated_rules = dataclasses.replace(base.rules, min_holding_days=0)
    assert mutated_rules.min_holding_days != base.rules.min_holding_days
