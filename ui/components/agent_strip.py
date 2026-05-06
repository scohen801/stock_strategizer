"""5 horizontal cards — one per agent. Each card shows the persona avatar
(colored circle + initial), final value, return %, and a sparkline equity curve.
"""
from __future__ import annotations

import streamlit as st

from sim.schemas import BacktestResult, MultiBacktestResult
from ui.theme import color_for, label_for


def render_agent_strip(multi: MultiBacktestResult) -> None:
    cols = st.columns(len(multi.results))
    for col, result in zip(cols, multi.results):
        with col:
            _render_card(result)


def _render_card(result: BacktestResult) -> None:
    color = color_for(result.agent)
    label = label_for(result.agent)
    initial = result.agent[0].upper()
    final = result.equity_curve[-1].equity if result.equity_curve else result.starting_capital
    ret_pct = (final / result.starting_capital - 1.0) * 100.0
    arrow = "▲" if ret_pct >= 0 else "▼"
    arrow_color = "#16A34A" if ret_pct >= 0 else "#DC2626"

    if result.judge_score is not None:
        score = result.judge_score.score
        sc_color = "#16A34A" if score >= 75 else ("#D97706" if score >= 50 else "#DC2626")
        adherence_html = (
            f"<div style='margin-top:6px; display:flex; align-items:center; gap:6px'>"
            f"<span style='font-size:0.72rem; color:#6B7280'>Adherence</span>"
            f"<span style='font-weight:700; color:{sc_color}; font-size:0.9rem'>"
            f"{score}/100</span></div>"
        )
    else:
        adherence_html = ""

    st.markdown(
        f"""
        <div style='border:1px solid #E5E7EB; border-radius:10px; padding:10px;
                    border-top:4px solid {color}; background:#FAFAFA'>
          <div style='display:flex; align-items:center; gap:8px'>
            <div style='width:32px; height:32px; border-radius:50%;
                        background:{color}; color:white; display:flex;
                        align-items:center; justify-content:center; font-weight:700'>
              {initial}
            </div>
            <div style='font-weight:600; font-size:0.95rem'>{label}</div>
          </div>
          <div style='margin-top:8px; font-size:1.4rem; font-weight:700'>
            ${final:,.0f}
          </div>
          <div style='color:{arrow_color}; font-weight:600; font-size:0.9rem'>
            {arrow} {ret_pct:+.2f}%
          </div>
          <div style='color:#6B7280; font-size:0.78rem; margin-top:4px'>
            Sharpe {result.metrics.sharpe:.2f} · DD {result.metrics.max_drawdown*100:.1f}% · {result.metrics.num_trades} trades
          </div>
          {adherence_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sparkline of equity
    if result.equity_curve:
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[s.date for s in result.equity_curve],
            y=[s.equity for s in result.equity_curve],
            mode="lines",
            line=dict(color=color, width=1.6),
            hoverinfo="skip",
        ))
        fig.update_layout(
            height=70, margin=dict(l=0, r=0, t=4, b=4),
            showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
            xaxis=dict(visible=False), yaxis=dict(visible=False),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
