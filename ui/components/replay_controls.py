"""Replay controls component.

Displays a step-through UI for the highlight reel / full replay.
Each frame shows the equity curve up to that point, any trade that fired,
and the narration segment (if one exists).

Because Streamlit re-runs on every widget interaction, state is managed via
st.session_state.replay_frame_idx.
"""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from orchestrator.replay import ReplayFrame
from sim.schemas import BacktestResult
from ui.theme import color_for, label_for


def render_replay_controls(
    frames: list[ReplayFrame],
    results: list[BacktestResult],
) -> None:
    if not frames:
        return

    st.markdown("#### Highlight Reel")

    n = len(frames)
    idx = st.session_state.get("replay_frame_idx", 0)
    idx = max(0, min(idx, n - 1))

    col_prev, col_slider, col_next = st.columns([1, 8, 1])
    with col_prev:
        if st.button("◀", key="replay_prev", disabled=(idx == 0)):
            st.session_state.replay_frame_idx = idx - 1
            st.rerun()
    with col_slider:
        new_idx = st.slider(
            "Frame", min_value=0, max_value=n - 1,
            value=idx, key="replay_slider",
            format="",
        )
        if new_idx != idx:
            st.session_state.replay_frame_idx = new_idx
            idx = new_idx
    with col_next:
        if st.button("▶", key="replay_next", disabled=(idx == n - 1)):
            st.session_state.replay_frame_idx = idx + 1
            st.rerun()

    frame = frames[idx]

    # Show narration text for this frame.
    if frame.narration:
        em_style = "font-weight:700; font-size:1.05rem;" if frame.is_emphasis else ""
        st.markdown(
            f"<div style='background:#F0F9FF; border-left:3px solid #0EA5E9; "
            f"padding:8px 14px; border-radius:0 8px 8px 0; {em_style}'>"
            f"<span style='color:#6B7280; font-size:0.78rem'>{frame.sim_date}</span><br>"
            f"{frame.narration.text}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"Date: {frame.sim_date}")

    # Show any trades that fired today.
    if frame.trades_today:
        trade_chips = []
        for t in frame.trades_today:
            side_color = "#16A34A" if t.side.value == "BUY" else "#DC2626"
            trade_chips.append(
                f"<span style='background:{side_color}22; border:1px solid {side_color}66; "
                f"border-radius:12px; padding:1px 9px; font-size:0.8rem; color:{side_color}; "
                f"margin-right:6px'>{t.side.value} {t.qty:.2f} @ ${t.price:.2f}</span>"
            )
        st.markdown("".join(trade_chips), unsafe_allow_html=True)

    # Equity chart showing curve up to this frame, with a vertical marker.
    fig = go.Figure()
    for result in results:
        color = color_for(result.agent)
        visible_snaps = frame.equity_curve_so_far
        if visible_snaps:
            fig.add_trace(go.Scatter(
                x=[s.date for s in visible_snaps],
                y=[s.equity for s in visible_snaps],
                name=label_for(result.agent),
                line=dict(color=color, width=2),
                mode="lines",
            ))

    # Vertical line at current frame date.
    fig.add_vline(
        x=frame.sim_date,
        line_dash="dot", line_color="#6B7280", line_width=1.5,
        annotation_text=frame.sim_date,
        annotation_position="top right",
    )

    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=20, b=10),
        showlegend=(len(results) > 1),
        legend=dict(orientation="h", y=1.1),
        xaxis_title=None, yaxis_title="Equity ($)",
        hovermode="x unified",
        plot_bgcolor="#FAFAFA",
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.caption(f"Frame {idx + 1} / {n}")
