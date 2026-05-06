"""Hero chart: price + overlaid equity curve(s) + trade markers + buy-and-hold.

Two entry points:
    build_hero_figure       — single-agent (M1/M2)
    build_hero_figure_multi — N agents racing (M3+), with one equity curve per
                              agent and trade markers color-coded by agent.

M8 polish:
  - Drawdown shading on both single and multi equity panels
  - Glowing trade markers (larger + colored border)
  - Jump-to-date vertical line (driven by debate citation selectbox)
  - Smoother grid + paper background
"""
from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sim.schemas import Action, BacktestResult, MultiBacktestResult
from ui.theme import color_for, label_for


def build_hero_figure(
    result: BacktestResult,
    price_df: pd.DataFrame,
    jump_date: Optional[str] = None,
) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.55, 0.45],
        vertical_spacing=0.04,
        subplot_titles=(f"{result.ticker} price + trades", "Equity curve vs Buy & Hold"),
    )

    # Row 1: price line
    fig.add_trace(
        go.Scatter(
            x=price_df.index, y=price_df["close"],
            mode="lines",
            line=dict(color="#1F2937", width=1.6),
            name=f"{result.ticker} close",
            hovertemplate="%{x|%Y-%m-%d}  $%{y:.2f}<extra></extra>",
        ),
        row=1, col=1,
    )

    # Row 1: trade markers
    buy_x = [t.fill_date for t in result.trades if t.side == Action.BUY]
    buy_y = [t.price for t in result.trades if t.side == Action.BUY]
    sell_x = [t.fill_date for t in result.trades if t.side == Action.SELL]
    sell_y = [t.price for t in result.trades if t.side == Action.SELL]
    if buy_x:
        fig.add_trace(
            go.Scatter(
                x=buy_x, y=buy_y, mode="markers", name="Buys",
                marker=dict(symbol="triangle-up", size=14, color="#16A34A",
                            line=dict(color="#DCFCE7", width=2)),
                hovertemplate="BUY %{x|%Y-%m-%d}  $%{y:.2f}<extra></extra>",
            ),
            row=1, col=1,
        )
    if sell_x:
        fig.add_trace(
            go.Scatter(
                x=sell_x, y=sell_y, mode="markers", name="Sells",
                marker=dict(symbol="triangle-down", size=14, color="#DC2626",
                            line=dict(color="#FEE2E2", width=2)),
                hovertemplate="SELL %{x|%Y-%m-%d}  $%{y:.2f}<extra></extra>",
            ),
            row=1, col=1,
        )

    # Row 2: strategy equity curve
    eq_x = [s.date for s in result.equity_curve]
    eq_y = [s.equity for s in result.equity_curve]
    fig.add_trace(
        go.Scatter(
            x=eq_x, y=eq_y, mode="lines",
            name=label_for(result.agent),
            line=dict(color=color_for(result.agent), width=2.2),
            hovertemplate="%{x|%Y-%m-%d}  $%{y:,.0f}<extra></extra>",
        ),
        row=2, col=1,
    )

    # Row 2: buy & hold dashed baseline
    if result.buy_and_hold_curve:
        bh_x = [s.date for s in result.buy_and_hold_curve]
        bh_y = [s.equity for s in result.buy_and_hold_curve]
        fig.add_trace(
            go.Scatter(
                x=bh_x, y=bh_y, mode="lines",
                name=label_for("buy_and_hold"),
                line=dict(color=color_for("buy_and_hold"), width=1.8, dash="dash"),
                hovertemplate="%{x|%Y-%m-%d}  $%{y:,.0f}<extra></extra>",
            ),
            row=2, col=1,
        )

    # Drawdown shading on equity panel
    _shade_drawdowns(fig, eq_x, eq_y, row=2)

    # Jump-to-date vertical marker (from debate citation or replay).
    if jump_date:
        for row_n in (1, 2):
            fig.add_vline(
                x=jump_date, line_dash="dot", line_color="#7C3AED", line_width=1.8,
                annotation_text=jump_date, annotation_position="top right",
                row=row_n, col=1,
            )

    fig.update_layout(
        height=720,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
        plot_bgcolor="#FAFAFA",
        paper_bgcolor="white",
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Portfolio ($)", row=2, col=1)
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", gridwidth=0.5)
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", gridwidth=0.5)
    return fig


def build_hero_figure_multi(
    multi: MultiBacktestResult,
    price_df: pd.DataFrame,
    jump_date: Optional[str] = None,
) -> go.Figure:
    """Top: price + agent-colored trade markers. Bottom: N equity curves + B&H."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.55, 0.45],
        vertical_spacing=0.04,
        subplot_titles=(f"{multi.ticker} price + trades (color = agent)",
                        "Equity curves"),
    )

    fig.add_trace(
        go.Scatter(
            x=price_df.index, y=price_df["close"],
            mode="lines",
            line=dict(color="#1F2937", width=1.5),
            name=f"{multi.ticker} close",
            hovertemplate="%{x|%Y-%m-%d}  $%{y:.2f}<extra></extra>",
        ),
        row=1, col=1,
    )

    # Per-agent trade markers, color-coded
    for r in multi.results:
        c = color_for(r.agent)
        buys = [(t.fill_date, t.price) for t in r.trades if t.side == Action.BUY]
        sells = [(t.fill_date, t.price) for t in r.trades if t.side == Action.SELL]
        if buys:
            fig.add_trace(
                go.Scatter(
                    x=[b[0] for b in buys], y=[b[1] for b in buys],
                    mode="markers",
                    name=f"{label_for(r.agent)} BUY",
                    marker=dict(symbol="triangle-up", size=10, color=c,
                                line=dict(color="white", width=1)),
                    hovertemplate=f"{label_for(r.agent)} BUY %{{x|%Y-%m-%d}}  $%{{y:.2f}}<extra></extra>",
                    showlegend=False,
                ),
                row=1, col=1,
            )
        if sells:
            fig.add_trace(
                go.Scatter(
                    x=[s[0] for s in sells], y=[s[1] for s in sells],
                    mode="markers",
                    name=f"{label_for(r.agent)} SELL",
                    marker=dict(symbol="triangle-down", size=10, color=c,
                                line=dict(color="white", width=1)),
                    hovertemplate=f"{label_for(r.agent)} SELL %{{x|%Y-%m-%d}}  $%{{y:.2f}}<extra></extra>",
                    showlegend=False,
                ),
                row=1, col=1,
            )

    # Equity curves overlaid, one per agent
    for r in multi.results:
        c = color_for(r.agent)
        fig.add_trace(
            go.Scatter(
                x=[s.date for s in r.equity_curve],
                y=[s.equity for s in r.equity_curve],
                mode="lines",
                name=label_for(r.agent),
                line=dict(color=c, width=2),
                hovertemplate=label_for(r.agent) + "  %{x|%Y-%m-%d}  $%{y:,.0f}<extra></extra>",
            ),
            row=2, col=1,
        )

    if multi.buy_and_hold_curve:
        fig.add_trace(
            go.Scatter(
                x=[s.date for s in multi.buy_and_hold_curve],
                y=[s.equity for s in multi.buy_and_hold_curve],
                mode="lines",
                name=label_for("buy_and_hold"),
                line=dict(color=color_for("buy_and_hold"), width=1.5, dash="dash"),
                hovertemplate="B&H  %{x|%Y-%m-%d}  $%{y:,.0f}<extra></extra>",
            ),
            row=2, col=1,
        )

    # Drawdown shading on the best-performing agent's equity curve.
    if multi.results:
        best = max(multi.results, key=lambda r: r.metrics.total_return)
        dd_x = [s.date for s in best.equity_curve]
        dd_y = [s.equity for s in best.equity_curve]
        _shade_drawdowns(fig, dd_x, dd_y, row=2)

    # Jump-to-date vertical marker.
    if jump_date:
        for row_n in (1, 2):
            fig.add_vline(
                x=jump_date, line_dash="dot", line_color="#7C3AED", line_width=1.8,
                annotation_text=jump_date, annotation_position="top right",
                row=row_n, col=1,
            )

    fig.update_layout(
        height=720,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
        plot_bgcolor="#FAFAFA",
        paper_bgcolor="white",
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Portfolio ($)", row=2, col=1)
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", gridwidth=0.5)
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", gridwidth=0.5)
    return fig


def _shade_drawdowns(fig: go.Figure, x, y, row: int, threshold: float = -0.05) -> None:
    """Shade contiguous drawdown periods deeper than `threshold` light red."""
    if not x or len(x) < 2:
        return
    running_max = y[0]
    in_dd = False
    dd_start = None
    for i, v in enumerate(y):
        if v > running_max:
            running_max = v
        dd = (v / running_max) - 1.0 if running_max > 0 else 0.0
        if dd <= threshold and not in_dd:
            in_dd = True
            dd_start = x[i]
        elif dd > threshold and in_dd:
            in_dd = False
            fig.add_vrect(
                x0=dd_start, x1=x[i],
                fillcolor="#FCA5A5", opacity=0.18, line_width=0,
                row=row, col=1,
            )
    if in_dd and dd_start is not None:
        fig.add_vrect(
            x0=dd_start, x1=x[-1],
            fillcolor="#FCA5A5", opacity=0.18, line_width=0,
            row=row, col=1,
        )
