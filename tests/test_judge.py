"""Judge agent: deterministic via LLM cache, citations parse cleanly,
prompt actually includes the persona's philosophy."""
from datetime import date
from pathlib import Path

import pytest

from agents.base import PersonaConfig
from agents.judge import JudgeAgent, _build_user_message
from infra.config import get_settings
from infra.llm_client import LLMClient
from sim.metrics import compute_metrics
from sim.rule_enforcer import PersonaRules
from sim.schemas import (
    Action, BacktestResult, CitedDecision, Decision, DecisionRecord,
    EquitySnapshot, JudgeScore, Trade,
)


def _persona() -> PersonaConfig:
    return PersonaConfig(
        name="testpersona",
        display_name="Test",
        color="#000000",
        system_prompt="UNIQUE_SENTINEL_PHRASE_FOR_PHILOSOPHY",
        rules=PersonaRules(min_holding_days=30, max_position_fraction=0.5,
                           min_buy_size=0.4, cooldown_after_loss_days=7),
        rag_collection="testpersona",
    )


def _stub_result() -> BacktestResult:
    decisions = [
        DecisionRecord(sim_date=date(2023, 1, 2),
                       decision=Decision(action=Action.BUY, size=0.5,
                                          conviction=0.8, rationale="seed buy")),
        DecisionRecord(sim_date=date(2023, 1, 9),
                       decision=Decision(action=Action.HOLD, size=0.0,
                                          conviction=0.5, rationale="hold")),
        DecisionRecord(sim_date=date(2023, 2, 6),
                       decision=Decision(action=Action.SELL, size=1.0,
                                          conviction=0.6, rationale="exit")),
    ]
    trades = [
        Trade(agent="testpersona", decision_date=date(2023, 1, 2),
              fill_date=date(2023, 1, 3), side=Action.BUY, qty=10.0,
              price=100.0, value=1000.0),
        Trade(agent="testpersona", decision_date=date(2023, 2, 6),
              fill_date=date(2023, 2, 7), side=Action.SELL, qty=10.0,
              price=120.0, value=1200.0),
    ]
    eq = [EquitySnapshot(agent="testpersona", date=date(2023, 1, 2),
                         cash=1000, shares=0, price=100, equity=1000)]
    metrics = compute_metrics(eq, [200.0], [35], starting_capital=1000.0)
    return BacktestResult(
        agent="testpersona", ticker="TEST",
        start=date(2023, 1, 2), end=date(2023, 2, 7),
        starting_capital=1000.0, trades=trades, equity_curve=eq,
        metrics=metrics, decisions=decisions,
    )


@pytest.fixture
def llm(tmp_path: Path):
    settings = get_settings()
    object.__setattr__(settings, "openai_api_key", "sk-test")
    object.__setattr__(settings, "dry_run", False)
    return LLMClient(settings, logger=None, cache_path=tmp_path / "llm.sqlite")


def test_user_message_contains_philosophy_and_decisions():
    msg = _build_user_message(_persona(), _stub_result())
    assert "UNIQUE_SENTINEL_PHRASE_FOR_PHILOSOPHY" in msg
    # Rule values must surface so the judge can score against them.
    assert "min_holding_days: 30" in msg
    assert "min_buy_size: 0.4" in msg
    # All actionable decisions present in the sample.
    assert "2023-01-02" in msg
    assert "2023-02-06" in msg
    # Trades surfaced.
    assert "BUY" in msg and "SELL" in msg


def test_judge_uses_role_judge(llm, monkeypatch):
    """The judge must request role='judge' so the model swap works as advertised."""
    captured: dict = {}

    def fake(*, schema, **kw):
        captured["schema"] = schema
        return JudgeScore(score=80, rationale="ok",
                          high_adherence_examples=[], low_adherence_examples=[]), 200, 50

    monkeypatch.setattr(llm, "_call_api", fake)

    # Monkeypatch _call_api to also capture the role via the structured() call.
    orig_structured = llm.structured
    seen_roles: list[str] = []

    def wrapped(role, **kw):
        seen_roles.append(role)
        return orig_structured(role, **kw)

    monkeypatch.setattr(llm, "structured", wrapped)

    judge = JudgeAgent(llm=llm)
    out = judge.score(_persona(), _stub_result())
    assert out.score == 80
    assert "judge" in seen_roles
    assert captured["schema"] is JudgeScore


def test_judge_deterministic_via_cache(llm, monkeypatch):
    calls = {"n": 0}

    def fake(*, schema, **kw):
        calls["n"] += 1
        return JudgeScore(
            score=72,
            rationale="The persona honored its hold rule but nibbled twice.",
            high_adherence_examples=[CitedDecision(sim_date=date(2023, 1, 2),
                                                   critique="seed buy aligns with philosophy")],
            low_adherence_examples=[CitedDecision(sim_date=date(2023, 2, 6),
                                                  critique="exit was generic")],
        ), 100, 20

    monkeypatch.setattr(llm, "_call_api", fake)

    judge = JudgeAgent(llm=llm)
    persona = _persona()
    result = _stub_result()
    s1 = judge.score(persona, result)
    s2 = judge.score(persona, result)
    assert calls["n"] == 1                    # second call served from cache
    assert s1.model_dump_json() == s2.model_dump_json()


def test_judge_score_clamped_to_0_100():
    """JudgeScore is a Pydantic model with ge=0, le=100; out-of-range fails fast."""
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        JudgeScore(score=150, rationale="x")
    with pytest.raises(ValidationError):
        JudgeScore(score=-1, rationale="x")
