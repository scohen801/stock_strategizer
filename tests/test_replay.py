"""M8: Replay engine + Broadcaster tests."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from agents.broadcaster import BroadcasterAgent, _select_key_dates
from infra.config import get_settings
from infra.llm_client import LLMClient
from orchestrator.replay import ReplayFrame, highlight_reel, replay_frames
from sim.metrics import compute_metrics
from sim.schemas import (
    Action, BacktestResult, DecisionRecord, Decision,
    EquitySnapshot, NarrationScript, NarrationSegment, Trade,
)
from tests.fixtures.synthetic import linear_uptrend


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result_with_trades() -> BacktestResult:
    eq = [
        EquitySnapshot(agent="warren", date=date(2023, 1, d),
                       cash=0, shares=10, price=100 + d, equity=1000 + d * 10)
        for d in range(2, 32)
    ]
    trades = [
        Trade(agent="warren", decision_date=date(2023, 1, 9),
              fill_date=date(2023, 1, 10), side=Action.BUY,
              qty=9.0, price=110.0, value=990.0),
        Trade(agent="warren", decision_date=date(2023, 1, 23),
              fill_date=date(2023, 1, 24), side=Action.SELL,
              qty=9.0, price=125.0, value=1125.0),
    ]
    metrics = compute_metrics(eq, [135.0], [14], starting_capital=1000.0)
    return BacktestResult(
        agent="warren", ticker="AAPL",
        start=date(2023, 1, 2), end=date(2023, 1, 31),
        starting_capital=1000.0, trades=trades, equity_curve=eq,
        metrics=metrics,
        decisions=[
            DecisionRecord(sim_date=date(2023, 1, 9),
                           decision=Decision(action=Action.BUY, size=0.9,
                                              conviction=0.8, rationale="go"))
        ],
    )


@pytest.fixture
def llm(tmp_path: Path):
    settings = get_settings()
    object.__setattr__(settings, "openai_api_key", "sk-test")
    object.__setattr__(settings, "dry_run", False)
    return LLMClient(settings, logger=None, cache_path=tmp_path / "llm.sqlite")


# ---------------------------------------------------------------------------
# NarrationScript schema
# ---------------------------------------------------------------------------

def test_narration_script_full_text():
    script = NarrationScript(
        agent="warren", ticker="AAPL",
        segments=[
            NarrationSegment(sim_date="2023-01-02", text="We open the position."),
            NarrationSegment(sim_date="2023-01-10", text="Strong momentum!", emphasis=True),
        ],
    )
    full = script.full_text()
    assert "We open" in full
    assert "Strong momentum" in full


def test_narration_script_segment_for_date():
    script = NarrationScript(
        agent="x", ticker="X",
        segments=[NarrationSegment(sim_date="2023-06-01", text="Hello")],
    )
    assert script.segment_for_date("2023-06-01") is not None
    assert script.segment_for_date("9999-01-01") is None


# ---------------------------------------------------------------------------
# replay_frames
# ---------------------------------------------------------------------------

def test_replay_frames_count():
    result = _make_result_with_trades()
    frames = replay_frames(result)
    assert len(frames) == len(result.equity_curve)


def test_replay_frames_cumulative_growth():
    result = _make_result_with_trades()
    frames = replay_frames(result)
    # Each frame's equity_curve_so_far should grow monotonically in length.
    for i, frame in enumerate(frames):
        assert len(frame.equity_curve_so_far) == i + 1


def test_replay_frames_trade_on_correct_date():
    result = _make_result_with_trades()
    frames = replay_frames(result)
    buy_frame = next((f for f in frames if f.sim_date == "2023-01-10"), None)
    assert buy_frame is not None
    assert len(buy_frame.trades_today) == 1
    assert buy_frame.trades_today[0].side == Action.BUY


def test_replay_frames_with_narration():
    result = _make_result_with_trades()
    script = NarrationScript(
        agent="warren", ticker="AAPL",
        segments=[NarrationSegment(sim_date="2023-01-10", text="Big buy today!", emphasis=True)],
    )
    frames = replay_frames(result, script=script)
    f = next((f for f in frames if f.sim_date == "2023-01-10"), None)
    assert f is not None
    assert f.narration is not None
    assert f.is_emphasis is True


def test_replay_frames_empty_equity():
    from sim.schemas import BacktestResult
    from sim.metrics import compute_metrics
    eq = []
    metrics = compute_metrics(
        [EquitySnapshot(agent="x", date=date(2023, 1, 2),
                        cash=1000, shares=0, price=0, equity=1000)],
        [], [], starting_capital=1000.0,
    )
    result = BacktestResult(
        agent="x", ticker="X", start=date(2023, 1, 2), end=date(2023, 1, 2),
        starting_capital=1000.0, trades=[], equity_curve=[], metrics=metrics,
    )
    assert replay_frames(result) == []


# ---------------------------------------------------------------------------
# highlight_reel
# ---------------------------------------------------------------------------

def test_highlight_reel_count():
    result = _make_result_with_trades()
    reel = highlight_reel(result, n=5)
    assert len(reel) <= 5
    assert len(reel) >= 1


def test_highlight_reel_sorted_chronologically():
    result = _make_result_with_trades()
    reel = highlight_reel(result, n=5)
    dates = [f.sim_date for f in reel]
    assert dates == sorted(dates)


def test_highlight_reel_includes_first_and_last():
    result = _make_result_with_trades()
    reel = highlight_reel(result, n=5)
    all_dates = {f.sim_date for f in reel}
    assert str(result.equity_curve[0].date) in all_dates
    assert str(result.equity_curve[-1].date) in all_dates


def test_highlight_reel_includes_trade_dates():
    result = _make_result_with_trades()
    reel = highlight_reel(result, n=8)
    reel_dates = {f.sim_date for f in reel}
    for t in result.trades:
        assert str(t.fill_date) in reel_dates


# ---------------------------------------------------------------------------
# BroadcasterAgent key-date selection
# ---------------------------------------------------------------------------

def test_select_key_dates_includes_trade_dates():
    result = _make_result_with_trades()
    dates = _select_key_dates(result, max_dates=10)
    for t in result.trades:
        assert str(t.fill_date) in dates


def test_select_key_dates_within_max():
    result = _make_result_with_trades()
    dates = _select_key_dates(result, max_dates=4)
    assert len(dates) <= 4


def test_broadcaster_calls_role_broadcaster(monkeypatch, llm):
    seen_roles: list[str] = []

    def fake_structured(role, system, user, schema, **kw):
        seen_roles.append(role)
        return NarrationScript(
            agent="warren", ticker="AAPL",
            segments=[NarrationSegment(sim_date="2023-01-02", text="Opening.")],
        )

    monkeypatch.setattr(llm, "structured", fake_structured)

    result = _make_result_with_trades()
    agent = BroadcasterAgent(llm=llm)
    script = agent.narrate(result)

    assert "broadcaster" in seen_roles
    assert isinstance(script, NarrationScript)
    assert script.agent == "warren"


def test_broadcaster_deterministic_via_cache(monkeypatch, llm):
    calls = {"n": 0}

    def fake_call_api(*, model, system, user, schema, temperature, seed):
        calls["n"] += 1
        return NarrationScript(
            agent="warren", ticker="AAPL",
            segments=[
                NarrationSegment(sim_date="2023-01-02", text="Off we go."),
                NarrationSegment(sim_date="2023-01-31", text="Year ends strong.", emphasis=True),
            ],
        ), 80, 30

    monkeypatch.setattr(llm, "_call_api", fake_call_api)

    result = _make_result_with_trades()
    broadcaster = BroadcasterAgent(llm=llm)
    s1 = broadcaster.narrate(result)
    s2 = broadcaster.narrate(result)
    assert calls["n"] == 1
    assert s1.model_dump_json() == s2.model_dump_json()


# ---------------------------------------------------------------------------
# Replay segment alignment
# ---------------------------------------------------------------------------

def test_replay_segment_timestamps_on_real_dates():
    """Every narration segment sim_date must map to a real equity snapshot date."""
    result = _make_result_with_trades()
    eq_dates = {str(s.date) for s in result.equity_curve}
    key_dates = _select_key_dates(result, max_dates=8)
    for d in key_dates:
        assert d in eq_dates
