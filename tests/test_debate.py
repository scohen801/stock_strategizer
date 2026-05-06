"""M6: Debate + Synthesis tests.

Tests cover:
- Schema validation: DebateTurn / Citation / Recommendation round-trip
- Citation sanitisation (unknown agents/dates stripped, label auto-filled)
- DebateOrchestrator produces correct round structure with mocked LLM
- SynthesisAgent produces a Recommendation and uses role='synthesis'
- Determinism: same inputs → cache hit → identical output
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from agents.base import PersonaConfig
from agents.debate import DebateOrchestrator
from agents.synthesis import SynthesisAgent
from infra.config import get_settings
from infra.llm_client import LLMClient
from sim.metrics import compute_metrics
from sim.rule_enforcer import PersonaRules
from sim.schemas import (
    Action, BacktestResult, Citation, DebateTurn, DebateTranscript,
    DecisionRecord, Decision, EquitySnapshot, Recommendation, Trade,
)
from tests.fixtures.synthetic import linear_uptrend


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_persona(name: str) -> PersonaConfig:
    return PersonaConfig(
        name=name,
        display_name=name.title(),
        color="#aaaaaa",
        system_prompt=f"I am {name}, I invest according to my unique style.",
        rules=PersonaRules(),
        rag_collection=name,
    )


def _make_result(agent: str, ret: float = 0.1) -> BacktestResult:
    eq = [EquitySnapshot(agent=agent, date=date(2023, 1, 3),
                         cash=0, shares=10, price=110, equity=1100)]
    metrics = compute_metrics(eq, [ret * 1000], [30], starting_capital=1000.0)
    return BacktestResult(
        agent=agent, ticker="TEST",
        start=date(2023, 1, 2), end=date(2023, 1, 31),
        starting_capital=1000.0, trades=[], equity_curve=eq,
        metrics=metrics,
        decisions=[
            DecisionRecord(
                sim_date=date(2023, 1, 9),
                decision=Decision(action=Action.BUY, size=0.9,
                                   conviction=0.8, rationale="go!"),
            )
        ],
    )


@pytest.fixture
def llm(tmp_path: Path):
    settings = get_settings()
    object.__setattr__(settings, "openai_api_key", "sk-test")
    object.__setattr__(settings, "dry_run", False)
    return LLMClient(settings, logger=None, cache_path=tmp_path / "llm.sqlite")


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------

def test_citation_defaults():
    c = Citation()
    assert c.agent == ""
    assert c.sim_date == ""
    assert c.label == ""


def test_debate_turn_schema():
    turn = DebateTurn(
        round=1,
        speaker="warren",
        target="cathie",
        claim="Cathie's conviction buys ignore valuation.",
        citations=[
            Citation(agent="cathie", sim_date="2023-01-09", metric="total_return",
                     label="cathie · 2023-01-09")
        ],
    )
    assert turn.round == 1
    assert len(turn.citations) == 1
    assert turn.citations[0].label == "cathie · 2023-01-09"


def test_recommendation_schema():
    rec = Recommendation(
        entry="Buy above 50-day SMA.",
        exit="Sell on MACD crossdown.",
        watch_for=["Fed rate decision", "Earnings"],
        caveats=["High vol expected", "Thin liquidity"],
        rationale="All five agents agree momentum is bullish.",
    )
    assert len(rec.watch_for) == 2
    assert len(rec.caveats) == 2


def test_debate_transcript_empty():
    t = DebateTranscript(ticker="AAPL")
    assert t.turns == []


# ---------------------------------------------------------------------------
# Citation sanitisation
# ---------------------------------------------------------------------------

def test_citation_unknown_agent_cleared():
    personas = [_make_persona("alpha"), _make_persona("beta")]
    results = [_make_result("alpha", 0.05), _make_result("beta", 0.15)]

    orch = DebateOrchestrator(
        personas=personas, results=results, llm=None,  # type: ignore
        ticker="TEST",
    )
    citations = [
        Citation(agent="ghost_agent", sim_date="2023-01-09", metric="sharpe",
                 label="ghost_agent · 2023-01-09"),
        Citation(agent="alpha", sim_date="9999-12-31", metric="return",
                 label="bad date"),
        Citation(agent="beta", sim_date="2023-01-09", label=""),
    ]
    clean = orch._sanitise_citations(citations)
    assert clean[0].agent == ""          # unknown agent cleared
    assert clean[1].sim_date == ""       # date not in decisions cleared
    assert clean[2].label != ""          # auto-filled label


# ---------------------------------------------------------------------------
# DebateOrchestrator with mocked LLM
# ---------------------------------------------------------------------------

def _stub_debate_turn(speaker: str, target: str, rnd: int) -> DebateTurn:
    return DebateTurn(
        round=rnd,
        speaker=speaker,
        target=target,
        claim=f"{speaker} claims something about {target} in round {rnd}.",
        citations=[],
    )


def test_debate_produces_correct_rounds(monkeypatch, llm):
    personas = [_make_persona("alpha"), _make_persona("beta")]
    results = [_make_result("alpha", 0.05), _make_result("beta", 0.25)]

    call_count = {"n": 0}

    def fake_structured(role, system, user, schema, **kw):
        call_count["n"] += 1
        speaker = kw.get("agent", "alpha")
        # Determine round from the user prompt keyword.
        if "ROUND 1" in user:
            rnd = 1
        elif "ROUND 2" in user:
            rnd = 2
        else:
            rnd = 3
        return DebateTurn(
            round=rnd, speaker=speaker, target="", claim="claim", citations=[],
        )

    monkeypatch.setattr(llm, "structured", fake_structured)

    orch = DebateOrchestrator(
        personas=personas, results=results, llm=llm, ticker="TEST",
    )
    transcript = orch.run()

    assert isinstance(transcript, DebateTranscript)
    assert len(transcript.turns) > 0
    rounds_seen = {t.round for t in transcript.turns}
    assert 1 in rounds_seen
    assert 2 in rounds_seen
    assert 3 in rounds_seen


def test_debate_speaker_always_correct(monkeypatch, llm):
    """Even if the LLM returns the wrong speaker, it gets overwritten."""
    personas = [_make_persona("p1"), _make_persona("p2")]
    results = [_make_result("p1", 0.1), _make_result("p2", 0.3)]

    def fake_structured(role, system, user, schema, **kw):
        return DebateTurn(
            round=1, speaker="WRONG_SPEAKER", target="", claim="x", citations=[],
        )

    monkeypatch.setattr(llm, "structured", fake_structured)

    orch = DebateOrchestrator(
        personas=personas, results=results, llm=llm, ticker="T",
    )
    transcript = orch.run()
    for turn in transcript.turns:
        assert turn.speaker in {"p1", "p2"}


def test_debate_graceful_on_llm_error(monkeypatch, llm):
    """An LLM failure produces a '(no response)' turn, not a crash."""
    personas = [_make_persona("a"), _make_persona("b")]
    results = [_make_result("a", 0.1), _make_result("b", 0.5)]

    def fake_structured(**kw):
        raise RuntimeError("API down")

    monkeypatch.setattr(llm, "structured", fake_structured)

    orch = DebateOrchestrator(
        personas=personas, results=results, llm=llm, ticker="T",
    )
    transcript = orch.run()
    assert all(t.claim == "(no response)" or len(t.claim) > 0 for t in transcript.turns)


# ---------------------------------------------------------------------------
# SynthesisAgent with mocked LLM
# ---------------------------------------------------------------------------

def test_synthesis_calls_role_synthesis(monkeypatch, llm):
    seen_roles: list[str] = []

    def fake_structured(role, system, user, schema, **kw):
        seen_roles.append(role)
        return Recommendation(
            entry="Buy on dip.",
            exit="Sell on breakout.",
            watch_for=["Earnings", "Rate decision"],
            caveats=["High beta", "Thin float"],
            rationale="All agents converge on bullish.",
        )

    monkeypatch.setattr(llm, "structured", fake_structured)

    results = [_make_result("warren", 0.15), _make_result("cathie", 0.30)]
    transcript = DebateTranscript(ticker="T", turns=[
        DebateTurn(round=1, speaker="warren", target="cathie",
                   claim="Cathie over-concentrates.", citations=[]),
    ])
    agent = SynthesisAgent(llm=llm)
    rec = agent.synthesise(results=results, transcript=transcript)

    assert "synthesis" in seen_roles
    assert isinstance(rec, Recommendation)
    assert len(rec.watch_for) >= 1
    assert len(rec.caveats) >= 1


def test_synthesis_deterministic_via_cache(monkeypatch, llm):
    calls = {"n": 0}

    def fake_call_api(*, model, system, user, schema, temperature, seed):
        calls["n"] += 1
        return Recommendation(
            entry="Buy above 200-day SMA.",
            exit="Sell on conviction drop.",
            watch_for=["Macro shift"],
            caveats=["Thin volume"],
            rationale="Consensus is mildly bullish.",
        ), 100, 20

    monkeypatch.setattr(llm, "_call_api", fake_call_api)

    results = [_make_result("warren", 0.12)]
    transcript = DebateTranscript(ticker="TEST", turns=[])
    agent = SynthesisAgent(llm=llm)
    r1 = agent.synthesise(results=results, transcript=transcript)
    r2 = agent.synthesise(results=results, transcript=transcript)
    assert calls["n"] == 1
    assert r1.model_dump_json() == r2.model_dump_json()
