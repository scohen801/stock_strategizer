"""Stress-test robustness matrix.

Renders a Plotly heatmap with agents as rows and regimes as columns.
Cell value = the chosen metric (default: Sharpe ratio).
A second view shows per-regime leaderboard tables.
"""
from __future__ import annotations

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from orchestrator.stress_test import StressTestResult
from ui.theme import color_for, label_for


_METRIC_OPTIONS = {
    "sharpe": "Sharpe Ratio",
    "total_return": "Total Return",
    "max_drawdown": "Max Drawdown",
    "volatility": "Volatility",
    "win_rate": "Win Rate",
}


def render_stress_matrix(stress: StressTestResult) -> None:
    st.markdown("### Robustness Matrix")

    metric_key = st.selectbox(
        "Metric",
        options=list(_METRIC_OPTIONS.keys()),
        format_func=lambda k: _METRIC_OPTIONS[k],
        key="stress_metric_select",
    )

    matrix = stress.metric_matrix(metric_key)

    agents = stress.agents
    regimes = [r.name for r in stress.regimes]
    regime_labels = [r.display for r in stress.regimes]

    # Build z-values (agents as rows, regimes as columns).
    z_vals: list[list[float | None]] = []
    text_vals: list[list[str]] = []
    for agent in agents:
        row_z: list[float | None] = []
        row_t: list[str] = []
        for regime in regimes:
            v = matrix[agent].get(regime)
            if v is None:
                row_z.append(None)
                row_t.append("N/A")
            else:
                row_z.append(v)
                if metric_key in ("total_return", "max_drawdown", "volatility", "win_rate"):
                    row_t.append(f"{v*100:.1f}%")
                else:
                    row_t.append(f"{v:.2f}")
        z_vals.append(row_z)
        text_vals.append(row_t)

    agent_labels = [label_for(a) for a in agents]

    # Color scale: diverging around 0 for returns/drawdowns, sequential for Sharpe.
    colorscale = "RdYlGn" if metric_key not in ("max_drawdown", "volatility") else "RdYlGn_r"

    fig = go.Figure(go.Heatmap(
        z=z_vals,
        x=regime_labels,
        y=agent_labels,
        text=text_vals,
        texttemplate="%{text}",
        colorscale=colorscale,
        showscale=True,
        colorbar=dict(title=_METRIC_OPTIONS[metric_key]),
        hovertemplate="Agent: %{y}<br>Regime: %{x}<br>Value: %{text}<extra></extra>",
    ))
    fig.update_layout(
        height=max(300, 80 * len(agents)),
        margin=dict(l=20, r=20, t=40, b=20),
        title=f"{_METRIC_OPTIONS[metric_key]} — {stress.ticker}",
        xaxis=dict(side="top"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Per-regime detail tables in tabs.
    st.markdown("#### Per-Regime Detail")
    tabs = st.tabs(regime_labels)
    for tab, regime in zip(tabs, stress.regimes):
        with tab:
            rows = []
            for agent in agents:
                r = stress.get(agent, regime.name)
                if r is None:
                    continue
                m = r.metrics
                rows.append({
                    "Agent": label_for(agent),
                    "Return": f"{m.total_return*100:+.2f}%",
                    "Sharpe": f"{m.sharpe:.2f}",
                    "Max DD": f"{m.max_drawdown*100:.1f}%",
                    "Win Rate": f"{m.win_rate*100:.0f}%",
                    "Trades": m.num_trades,
                })
            if rows:
                # Sort by return.
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.write("No data for this regime.")
            if regime.description:
                st.caption(regime.description)
