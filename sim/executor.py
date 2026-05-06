"""Applies a Decision to a Portfolio at the next available open price.

Inputs:
    decision: agent's Decision (action, size 0..1, ...)
    portfolio: current Portfolio
    fill_bar: a one-row DataFrame for the fill date with at least 'open'
    fill_date: date of the fill bar
    config: execution config (commission, slippage)

Returns Trade if a trade happened, else None (HOLD or no-op).
"""
from __future__ import annotations

from datetime import date
from typing import Optional

import pandas as pd

from infra.config import Execution
from infra.logger import RunLogger
from sim.portfolio import Portfolio
from sim.schemas import Action, Decision, Trade


class Executor:
    def __init__(self, exec_cfg: Execution, logger: RunLogger | None = None) -> None:
        self.cfg = exec_cfg
        self._logger = logger

    def _log(self, event: str, **kwargs) -> None:
        if self._logger:
            self._logger.event(event, component="executor", **kwargs)

    def apply(
        self,
        decision: Decision,
        portfolio: Portfolio,
        fill_bar: pd.Series,
        decision_date: date,
        fill_date: date,
    ) -> Optional[Trade]:
        if decision.action == Action.HOLD or decision.size <= 0:
            return None

        raw_price = float(fill_bar["open"])
        slippage = raw_price * (self.cfg.slippage_bps / 10_000.0)
        price = raw_price + slippage if decision.action == Action.BUY else raw_price - slippage
        commission = self.cfg.commission_per_trade

        if decision.action == Action.BUY:
            available = max(portfolio.cash - commission, 0.0)
            if available <= 0:
                self._log(
                    "trade_rejected",
                    agent=portfolio.agent,
                    sim_date=str(decision_date),
                    payload={"reason": "no_cash"},
                )
                return None
            spend = available * decision.size
            qty = spend / price
            if qty <= 0:
                return None
            portfolio.cash -= commission
            portfolio.buy(qty=qty, price=price, fill_date=fill_date)
            trade = Trade(
                agent=portfolio.agent,
                decision_date=decision_date,
                fill_date=fill_date,
                side=Action.BUY,
                qty=qty,
                price=price,
                value=qty * price,
                commission=commission,
            )
        else:  # SELL
            if portfolio.shares <= 0:
                self._log(
                    "trade_rejected",
                    agent=portfolio.agent,
                    sim_date=str(decision_date),
                    payload={"reason": "no_position"},
                )
                return None
            qty = portfolio.shares * decision.size
            if qty <= 0:
                return None
            portfolio.cash -= commission
            portfolio.sell(qty=qty, price=price, fill_date=fill_date)
            trade = Trade(
                agent=portfolio.agent,
                decision_date=decision_date,
                fill_date=fill_date,
                side=Action.SELL,
                qty=qty,
                price=price,
                value=qty * price,
                commission=commission,
            )

        self._log(
            "trade_executed",
            agent=portfolio.agent,
            sim_date=str(decision_date),
            payload=trade.model_dump(mode="json"),
        )
        return trade
