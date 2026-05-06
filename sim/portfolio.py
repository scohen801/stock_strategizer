"""Cash + single-ticker position + equity tracking. M1 supports one ticker per
agent; this generalizes later if needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from sim.schemas import EquitySnapshot, Trade


@dataclass
class Lot:
    """One BUY's worth of shares, kept for win-rate / avg-holding accounting.
    SELLs consume lots FIFO."""
    qty: float
    price: float
    open_date: date


@dataclass
class Portfolio:
    agent: str
    ticker: str
    cash: float
    shares: float = 0.0
    lots: list[Lot] = field(default_factory=list)
    closed_trade_pnls: list[float] = field(default_factory=list)
    closed_trade_holding_days: list[int] = field(default_factory=list)
    # Most recent date on which a closing SELL produced negative PnL.
    # Used by RuleEnforcer.cooldown_after_loss_days. None if never.
    last_loss_date: date | None = None

    def equity(self, mark_price: float) -> float:
        return self.cash + self.shares * mark_price

    def snapshot(self, d: date, mark_price: float) -> EquitySnapshot:
        return EquitySnapshot(
            agent=self.agent,
            date=d,
            cash=self.cash,
            shares=self.shares,
            price=mark_price,
            equity=self.equity(mark_price),
        )

    def buy(self, qty: float, price: float, fill_date: date) -> None:
        if qty <= 0:
            return
        cost = qty * price
        self.cash -= cost
        self.shares += qty
        self.lots.append(Lot(qty=qty, price=price, open_date=fill_date))

    def sell(self, qty: float, price: float, fill_date: date) -> None:
        if qty <= 0 or self.shares <= 0:
            return
        qty = min(qty, self.shares)
        proceeds = qty * price
        self.cash += proceeds
        self.shares -= qty
        # FIFO consume lots
        remaining = qty
        while remaining > 1e-9 and self.lots:
            lot = self.lots[0]
            take = min(lot.qty, remaining)
            pnl = (price - lot.price) * take
            self.closed_trade_pnls.append(pnl)
            self.closed_trade_holding_days.append((fill_date - lot.open_date).days)
            if pnl < 0:
                self.last_loss_date = fill_date
            lot.qty -= take
            remaining -= take
            if lot.qty <= 1e-9:
                self.lots.pop(0)

    def open_holding_days(self, today: date) -> int:
        """Days since the OLDEST currently-open lot was opened (0 if flat)."""
        if not self.lots:
            return 0
        return (today - self.lots[0].open_date).days
