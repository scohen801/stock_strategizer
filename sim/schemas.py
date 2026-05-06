"""Pydantic schemas. These are the wire format between layers and (in M2+)
the response_format for OpenAI structured outputs. Renaming a field here is a
breaking change across the whole project.
"""
from __future__ import annotations

from datetime import date as _date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Action(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class Decision(BaseModel):
    """An agent's intention for one decision tick.

    `size` is a fraction of available cash (for BUY) or current position
    (for SELL), in [0, 1]. HOLD has size=0.
    """
    action: Action
    size: float = Field(ge=0.0, le=1.0)
    conviction: float = Field(ge=0.0, le=1.0)
    rationale: str = ""

    @field_validator("size")
    @classmethod
    def hold_has_zero_size(cls, v: float, info) -> float:
        return v


class Trade(BaseModel):
    agent: str
    decision_date: _date
    fill_date: _date
    side: Action            # BUY or SELL only (HOLDs aren't trades)
    qty: float
    price: float
    value: float
    commission: float = 0.0


class EquitySnapshot(BaseModel):
    agent: str
    date: _date
    cash: float
    shares: float
    price: float
    equity: float


class Metrics(BaseModel):
    total_return: float           # (final_equity / starting_capital) - 1
    cagr: float
    sharpe: float
    max_drawdown: float           # negative number, e.g. -0.23
    volatility: float             # annualized stddev of daily returns
    win_rate: float               # fraction of closed trades with positive PnL
    avg_holding_days: float
    num_trades: int


class DecisionRecord(BaseModel):
    sim_date: _date
    decision: Decision


class CitedDecision(BaseModel):
    sim_date: _date
    critique: str


class JudgeScore(BaseModel):
    """Philosophy-adherence score from the LLM judge agent (M4)."""
    score: int = Field(ge=0, le=100)
    rationale: str
    high_adherence_examples: list[CitedDecision] = []
    low_adherence_examples: list[CitedDecision] = []


class BacktestResult(BaseModel):
    agent: str
    ticker: str
    start: _date
    end: _date
    starting_capital: float
    trades: list[Trade]
    equity_curve: list[EquitySnapshot]
    metrics: Metrics
    buy_and_hold_curve: list[EquitySnapshot] = []
    buy_and_hold_metrics: Optional[Metrics] = None
    decisions: list[DecisionRecord] = []     # full reasoning log (M2+)
    judge_score: Optional[JudgeScore] = None # philosophy adherence (M4)


class Citation(BaseModel):
    """A reference to a specific moment in the backtest that supports a debate claim."""
    agent: str = ""          # which persona's decision/trade is being cited
    sim_date: str = ""       # ISO date string; empty means not date-specific
    metric: str = ""         # e.g. "sharpe", "max_drawdown", "total_return"
    label: str = ""          # human-readable chip label, e.g. "Warren · 2023-10-27"


class DebateTurn(BaseModel):
    """One agent's single utterance in a multi-round debate."""
    round: int                     # 1=critique, 2=rebuttal, 3=closing
    speaker: str                   # persona name
    target: str = ""               # persona being addressed (empty = general)
    claim: str                     # the statement
    citations: list[Citation] = []  # supporting citations


class DebateTranscript(BaseModel):
    """Complete debate record — all turns across all rounds."""
    ticker: str
    turns: list[DebateTurn] = []


class Recommendation(BaseModel):
    """Chief Strategist synthesis: distilled actionable advice."""
    entry: str             # when/how to enter a position
    exit: str              # when to exit
    watch_for: list[str]   # signals / events to monitor
    caveats: list[str]     # risks / caveats
    rationale: str         # one-paragraph synthesis rationale


class NarrationSegment(BaseModel):
    """One segment of the broadcaster's narration, anchored to a sim date."""
    sim_date: str          # ISO date
    text: str              # spoken text for this segment
    emphasis: bool = False # True → key dramatic moment (used by highlight reel)


class NarrationScript(BaseModel):
    """Full narration script produced by BroadcasterAgent."""
    agent: str
    ticker: str
    segments: list[NarrationSegment] = []

    def full_text(self) -> str:
        """Single string suitable for TTS."""
        return "  ".join(s.text for s in self.segments)

    def segment_for_date(self, iso_date: str) -> NarrationSegment | None:
        for s in self.segments:
            if s.sim_date == iso_date:
                return s
        return None


class MultiBacktestResult(BaseModel):
    """Aggregate of N agents racing on the same ticker/window/capital."""
    ticker: str
    start: _date
    end: _date
    starting_capital: float
    cadence: str
    results: list[BacktestResult]
    buy_and_hold_curve: list[EquitySnapshot] = []
    buy_and_hold_metrics: Optional[Metrics] = None

    def by_agent(self) -> dict[str, BacktestResult]:
        return {r.agent: r for r in self.results}

    def leaderboard(self) -> list[BacktestResult]:
        """Results sorted by total_return descending."""
        return sorted(self.results, key=lambda r: r.metrics.total_return, reverse=True)
