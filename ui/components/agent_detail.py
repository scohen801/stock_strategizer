"""Per-agent detail panel: expandable reasoning log of every decision the
agent issued, color-coded by action.
"""
from __future__ import annotations

import streamlit as st

from sim.schemas import Action, BacktestResult
from ui.theme import color_for, label_for


_ACTION_COLOR = {
    Action.BUY:  "#16A34A",
    Action.SELL: "#DC2626",
    Action.HOLD: "#94A3B8",
}


def render_agent_detail(result: BacktestResult, llm_totals: dict | None = None) -> None:
    color = color_for(result.agent)
    label = label_for(result.agent)

    st.markdown(
        f"<h4 style='border-left:4px solid {color}; padding-left:8px;'>"
        f"{label} — reasoning log</h4>",
        unsafe_allow_html=True,
    )

    if llm_totals:
        cols = st.columns(4)
        cols[0].metric("LLM calls", f"{llm_totals.get('calls', 0)}")
        cols[1].metric("Cache hits", f"{llm_totals.get('hits', 0)}")
        cols[2].metric("Cache misses", f"{llm_totals.get('misses', 0)}")
        cols[3].metric("Cost", f"${llm_totals.get('cost_usd', 0.0):.4f}")

    if result.judge_score is not None:
        js = result.judge_score
        sc = js.score
        sc_color = "#16A34A" if sc >= 75 else ("#D97706" if sc >= 50 else "#DC2626")
        st.markdown(
            f"**Philosophy adherence:** "
            f"<span style='color:{sc_color}; font-weight:700; font-size:1.1rem'>"
            f"{sc}/100</span>",
            unsafe_allow_html=True,
        )
        st.caption(js.rationale)
        if js.high_adherence_examples or js.low_adherence_examples:
            cols = st.columns(2)
            with cols[0]:
                st.markdown("**Aligned with philosophy:**")
                for ex in js.high_adherence_examples:
                    st.markdown(f"- `{ex.sim_date}` — {ex.critique}")
            with cols[1]:
                st.markdown("**Drifted from philosophy:**")
                for ex in js.low_adherence_examples:
                    st.markdown(f"- `{ex.sim_date}` — {ex.critique}")
        st.divider()

    if not result.decisions:
        st.info("No decisions recorded.")
        return

    # Compact summary table
    rows = []
    for d in result.decisions:
        rows.append({
            "date": d.sim_date.isoformat(),
            "action": d.decision.action.value,
            "size": round(d.decision.size, 3),
            "conviction": round(d.decision.conviction, 2),
            "rationale": d.decision.rationale,
        })
    st.dataframe(rows, use_container_width=True, height=320)

    # Per-decision expanders only for non-HOLD (the interesting ones)
    actionable = [d for d in result.decisions if d.decision.action != Action.HOLD]
    if actionable:
        st.caption(f"{len(actionable)} actionable decisions (BUY/SELL):")
        for d in actionable:
            ac = d.decision.action
            label_line = (
                f"<span style='color:{_ACTION_COLOR[ac]}; font-weight:600'>"
                f"{ac.value}</span> · {d.sim_date.isoformat()} · "
                f"size {d.decision.size:.2f} · conviction {d.decision.conviction:.2f}"
            )
            with st.expander(d.sim_date.isoformat() + "  —  " + ac.value):
                st.markdown(label_line, unsafe_allow_html=True)
                st.write(d.decision.rationale)
