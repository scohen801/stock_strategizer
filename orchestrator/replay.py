"""Replay engine.

Provides two public functions:

replay_frames(result) -> list[ReplayFrame]
    All trading days in order, each carrying the equity snapshots visible at
    that point, any trade executed that day, and the matching narration segment.

highlight_reel(result, n=5) -> list[ReplayFrame]
    The n most dramatic frames: largest single-day equity delta (up or down),
    trade days, the max-drawdown trough, and the final day.  Deduplicated and
    sorted chronologically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as _date

from sim.schemas import (
    BacktestResult, EquitySnapshot, NarrationScript, NarrationSegment, Trade,
)


@dataclass
class ReplayFrame:
    sim_date: str                        # ISO date string
    equity_curve_so_far: list[EquitySnapshot]  # snapshots up to & incl. this date
    trades_today: list[Trade]            # fills on this exact date
    narration: NarrationSegment | None   # matching narration segment (may be None)
    is_emphasis: bool = False            # broadcaster flagged this as dramatic


def replay_frames(
    result: BacktestResult,
    script: NarrationScript | None = None,
) -> list[ReplayFrame]:
    """All frames in chronological order."""
    if not result.equity_curve:
        return []

    frames: list[ReplayFrame] = []
    cumulative: list[EquitySnapshot] = []

    trade_by_date: dict[str, list[Trade]] = {}
    for t in result.trades:
        trade_by_date.setdefault(str(t.fill_date), []).append(t)

    for snap in result.equity_curve:
        cumulative.append(snap)
        iso = str(snap.date)
        seg = script.segment_for_date(iso) if script else None
        frames.append(ReplayFrame(
            sim_date=iso,
            equity_curve_so_far=list(cumulative),
            trades_today=trade_by_date.get(iso, []),
            narration=seg,
            is_emphasis=(seg.emphasis if seg else False),
        ))
    return frames


def highlight_reel(
    result: BacktestResult,
    n: int = 5,
    script: NarrationScript | None = None,
) -> list[ReplayFrame]:
    """Return the n most dramatic frames, sorted chronologically.

    Drama metric: |single-day equity delta| + bonus for trades + trough + peak.
    """
    if not result.equity_curve:
        return []

    all_frames = replay_frames(result, script)

    # Score each frame.
    scores: dict[str, float] = {}
    for i, frame in enumerate(all_frames):
        score = 0.0
        eq = frame.equity_curve_so_far[-1].equity
        if i > 0:
            prev_eq = all_frames[i - 1].equity_curve_so_far[-1].equity
            score += abs(eq - prev_eq)
        if frame.trades_today:
            score += 1e8   # always include trade days
        if frame.is_emphasis:
            score += 1e9
        scores[frame.sim_date] = score

    # Always include first, last, peak, trough.
    equities = [f.equity_curve_so_far[-1].equity for f in all_frames]
    must_include = {
        all_frames[0].sim_date,
        all_frames[-1].sim_date,
        all_frames[equities.index(max(equities))].sim_date,
        all_frames[equities.index(min(equities))].sim_date,
    }
    for d in must_include:
        scores[d] = scores.get(d, 0.0) + 5e9

    # Pick top n by score.
    ranked = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:n]
    selected = set(ranked)

    chosen = [f for f in all_frames if f.sim_date in selected]
    return sorted(chosen, key=lambda f: f.sim_date)
