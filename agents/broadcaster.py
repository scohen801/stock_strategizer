"""Broadcaster agent.

Reads a BacktestResult and produces a NarrationScript — a list of segments
each anchored to a sim_date with spoken text and an emphasis flag for
dramatic moments (large equity moves, first trade, max drawdown).

Script is capped at ~1500 words total so TTS stays under ~90 seconds.
"""
from __future__ import annotations

from infra.llm_client import LLMClient
from infra.logger import RunLogger
from sim.schemas import Action, BacktestResult, NarrationScript, NarrationSegment


_SYSTEM_PROMPT = """You are an energetic financial broadcaster narrating a stock trading backtest like a sports commentator.
Your tone is dramatic but factual.  Reference specific prices, dates, and percentages.
Keep each segment under 35 words.  The full script must stay under 1500 words total.
Focus on: the opening position, each major trade, peak equity moments, the worst drawdown, and the final result."""


def _build_user_message(result: BacktestResult) -> str:
    m = result.metrics
    # Pick the ~8 most dramatic dates to narrate.
    key_dates = _select_key_dates(result)

    date_lines = []
    for iso_date in key_dates:
        # Find closest equity snapshot.
        snap = next(
            (s for s in result.equity_curve if str(s.date) == iso_date), None
        )
        trade = next(
            (t for t in result.trades if str(t.fill_date) == iso_date), None
        )
        dec = next(
            (d for d in result.decisions if str(d.sim_date) == iso_date), None
        )
        parts = [f"DATE: {iso_date}"]
        if snap:
            parts.append(f"equity=${snap.equity:,.0f} price=${snap.price:.2f}")
        if trade:
            parts.append(f"trade: {trade.side.value} {trade.qty:.2f} @ ${trade.price:.2f}")
        if dec:
            rationale = dec.decision.rationale[:100]
            parts.append(f"rationale: {rationale}")
        date_lines.append("  " + "  |  ".join(parts))

    return (
        f"AGENT: {result.agent}  TICKER: {result.ticker}\n"
        f"PERIOD: {result.start} → {result.end}\n"
        f"FINAL RESULT: {m.total_return*100:+.1f}% return  Sharpe {m.sharpe:.2f}  "
        f"Max DD {m.max_drawdown*100:.1f}%  {m.num_trades} trades\n\n"
        f"KEY DATES TO NARRATE (one NarrationSegment per date):\n"
        + "\n".join(date_lines)
        + "\n\nReturn a NarrationScript JSON.  "
        "Set emphasis=true for the single most dramatic moment."
    )


def _select_key_dates(result: BacktestResult, max_dates: int = 8) -> list[str]:
    """Pick the ~8 most interesting dates: trades + max-drawdown point + final."""
    selected: list[str] = []

    # Always include first and last equity snapshot date.
    if result.equity_curve:
        selected.append(str(result.equity_curve[0].date))
        last = str(result.equity_curve[-1].date)

    # All trade fill dates.
    for t in result.trades:
        d = str(t.fill_date)
        if d not in selected:
            selected.append(d)

    # Max-drawdown point (equity trough).
    if result.equity_curve:
        trough = min(result.equity_curve, key=lambda s: s.equity)
        td = str(trough.date)
        if td not in selected:
            selected.append(td)

    # Peak equity point.
    if result.equity_curve:
        peak = max(result.equity_curve, key=lambda s: s.equity)
        pd_ = str(peak.date)
        if pd_ not in selected:
            selected.append(pd_)

    # Ensure final date present.
    if result.equity_curve and last not in selected:
        selected.append(last)

    # Trim to max.
    selected = sorted(set(selected))
    if len(selected) > max_dates:
        step = len(selected) // max_dates
        selected = selected[::step][:max_dates]

    return selected


class BroadcasterAgent:
    def __init__(self, llm: LLMClient, logger: RunLogger | None = None) -> None:
        self.llm = llm
        self.logger = logger

    def narrate(self, result: BacktestResult) -> NarrationScript:
        user = _build_user_message(result)
        script = self.llm.structured(
            role="broadcaster",
            system=_SYSTEM_PROMPT,
            user=user,
            schema=NarrationScript,
            agent=result.agent,
        )
        # Enforce agent/ticker fields in case LLM omits them.
        script.agent = result.agent
        script.ticker = result.ticker

        if self.logger:
            self.logger.event(
                "narration_complete",
                component="broadcaster",
                agent=result.agent,
                payload={
                    "segments": len(script.segments),
                    "total_words": sum(len(s.text.split()) for s in script.segments),
                    "emphasis_count": sum(1 for s in script.segments if s.emphasis),
                },
            )
        return script
