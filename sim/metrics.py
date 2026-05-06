"""Performance metrics. All inputs are an EquitySnapshot list (the equity curve)
plus the closed-trade PnL/holding-day lists from Portfolio.

Sharpe assumes 0% risk-free rate (good enough for class demo).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from sim.schemas import EquitySnapshot, Metrics


def compute_metrics(
    equity_curve: Sequence[EquitySnapshot],
    closed_trade_pnls: Sequence[float],
    closed_trade_holding_days: Sequence[int],
    starting_capital: float,
    trading_days_per_year: int = 252,
) -> Metrics:
    if not equity_curve:
        return Metrics(
            total_return=0.0, cagr=0.0, sharpe=0.0, max_drawdown=0.0,
            volatility=0.0, win_rate=0.0, avg_holding_days=0.0, num_trades=0,
        )

    eq = np.array([s.equity for s in equity_curve], dtype=float)
    final_equity = float(eq[-1])
    total_return = (final_equity / starting_capital) - 1.0

    n_days = len(eq)
    years = max(n_days / trading_days_per_year, 1e-9)
    cagr = (final_equity / starting_capital) ** (1.0 / years) - 1.0 if final_equity > 0 else -1.0

    daily_returns = np.diff(eq) / eq[:-1] if n_days > 1 else np.array([0.0])
    daily_returns = np.nan_to_num(daily_returns, nan=0.0, posinf=0.0, neginf=0.0)
    vol_daily = float(daily_returns.std(ddof=1)) if len(daily_returns) > 1 else 0.0
    volatility = vol_daily * math.sqrt(trading_days_per_year)
    mean_daily = float(daily_returns.mean()) if len(daily_returns) > 0 else 0.0
    sharpe = (mean_daily / vol_daily) * math.sqrt(trading_days_per_year) if vol_daily > 0 else 0.0

    running_max = np.maximum.accumulate(eq)
    drawdowns = (eq - running_max) / running_max
    max_drawdown = float(drawdowns.min()) if len(drawdowns) else 0.0

    n_closed = len(closed_trade_pnls)
    win_rate = (sum(1 for p in closed_trade_pnls if p > 0) / n_closed) if n_closed else 0.0
    avg_hold = (sum(closed_trade_holding_days) / n_closed) if n_closed else 0.0

    return Metrics(
        total_return=total_return,
        cagr=cagr,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        volatility=volatility,
        win_rate=win_rate,
        avg_holding_days=avg_hold,
        num_trades=n_closed,
    )


def buy_and_hold_curve(
    prices_df,
    starting_capital: float,
    agent_label: str = "buy_and_hold",
) -> list[EquitySnapshot]:
    """Compute the equity curve of buying at the first close and holding.

    Uses close prices for daily marks (consistent with mark-to-close in the sim).
    """
    if prices_df.empty:
        return []
    first_close = float(prices_df["close"].iloc[0])
    shares = starting_capital / first_close
    out: list[EquitySnapshot] = []
    for ts, row in prices_df.iterrows():
        px = float(row["close"])
        out.append(
            EquitySnapshot(
                agent=agent_label,
                date=ts.date(),
                cash=0.0,
                shares=shares,
                price=px,
                equity=shares * px,
            )
        )
    return out
