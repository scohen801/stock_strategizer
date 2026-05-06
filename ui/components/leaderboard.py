"""Leaderboard table — one row per agent, sorted by total return.
Color-coded by persona; B&H baseline shown at the bottom for comparison.
"""
from __future__ import annotations

import streamlit as st

from sim.schemas import MultiBacktestResult
from ui.theme import color_for, label_for


def render_leaderboard(multi: MultiBacktestResult) -> None:
    leaders = multi.leaderboard()
    bh = multi.buy_and_hold_metrics

    rows = []
    for rank, r in enumerate(leaders, start=1):
        m = r.metrics
        adherence = r.judge_score.score if r.judge_score is not None else "—"
        rows.append({
            "rank": rank,
            "agent": label_for(r.agent),
            "return %": round(m.total_return * 100, 2),
            "sharpe": round(m.sharpe, 2),
            "max DD %": round(m.max_drawdown * 100, 2),
            "vol %": round(m.volatility * 100, 2),
            "win rate %": round(m.win_rate * 100, 1),
            "avg hold (d)": round(m.avg_holding_days, 0),
            "trades": m.num_trades,
            "adherence": adherence,
            "final $": round(r.equity_curve[-1].equity if r.equity_curve else r.starting_capital, 2),
        })
    if bh:
        rows.append({
            "rank": "—",
            "agent": label_for("buy_and_hold"),
            "return %": round(bh.total_return * 100, 2),
            "sharpe": round(bh.sharpe, 2),
            "max DD %": round(bh.max_drawdown * 100, 2),
            "vol %": round(bh.volatility * 100, 2),
            "win rate %": "—",
            "avg hold (d)": "—",
            "trades": "—",
            "adherence": "—",
            "final $": round(multi.buy_and_hold_curve[-1].equity, 2) if multi.buy_and_hold_curve else round(multi.starting_capital, 2),
        })

    st.markdown("#### Leaderboard")
    st.dataframe(rows, use_container_width=True, hide_index=True)

    # Color legend
    chips = "  ".join(
        f"<span style='display:inline-block; width:10px; height:10px; "
        f"background:{color_for(r.agent)}; border-radius:50%; margin-right:4px'></span>"
        f"<span style='margin-right:14px'>{label_for(r.agent)}</span>"
        for r in multi.results
    )
    st.markdown(chips, unsafe_allow_html=True)
