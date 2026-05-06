"""Per-persona hard rules. Applied AFTER the LLM returns a Decision.

If a violation is detected, the agent re-prompts the LLM with the violation
explanation appended (max retries enforced by the agent), then forces HOLD if
still non-compliant.

M2 implements the rules Warren needs (min_holding_days, max_position_fraction,
forbid_action). M4 extends this with per-persona rules for the other 4 personas.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from sim.portfolio import Portfolio
from sim.schemas import Action, Decision


@dataclass
class PersonaRules:
    min_holding_days: int = 0
    max_position_fraction: float = 1.0
    forbid_action: list[str] = field(default_factory=list)
    # M4 additions:
    min_buy_size: float = 0.0           # BUY size must be >= this (no nibbling)
    cooldown_after_loss_days: int = 0   # after a losing close, no BUY for N days

    @classmethod
    def from_yaml(cls, raw: dict | None) -> "PersonaRules":
        raw = raw or {}
        return cls(
            min_holding_days=int(raw.get("min_holding_days", 0)),
            max_position_fraction=float(raw.get("max_position_fraction", 1.0)),
            forbid_action=list(raw.get("forbid_action", [])),
            min_buy_size=float(raw.get("min_buy_size", 0.0)),
            cooldown_after_loss_days=int(raw.get("cooldown_after_loss_days", 0)),
        )


@dataclass
class Violation:
    rule: str
    explanation: str           # human-readable string fed back into re-prompt


class RuleEnforcer:
    def __init__(self, rules: PersonaRules) -> None:
        self.rules = rules

    def check(
        self,
        decision: Decision,
        portfolio: Portfolio,
        today: date,
    ) -> Optional[Violation]:
        if decision.action.value in self.rules.forbid_action:
            return Violation(
                rule="forbid_action",
                explanation=(
                    f"You returned action={decision.action.value} but your rules "
                    f"forbid that action. Choose a different action."
                ),
            )

        if decision.action == Action.SELL and self.rules.min_holding_days > 0:
            held = portfolio.open_holding_days(today)
            if portfolio.shares > 0 and held < self.rules.min_holding_days:
                return Violation(
                    rule="min_holding_days",
                    explanation=(
                        f"You attempted to SELL after holding for only {held} day(s). "
                        f"Your minimum holding period is {self.rules.min_holding_days} days. "
                        f"You must HOLD instead (set action=HOLD, size=0)."
                    ),
                )

        if decision.action == Action.BUY and decision.size > self.rules.max_position_fraction:
            return Violation(
                rule="max_position_fraction",
                explanation=(
                    f"You returned BUY size={decision.size:.2f} but your maximum "
                    f"position fraction is {self.rules.max_position_fraction:.2f}. "
                    f"Reduce size to <= {self.rules.max_position_fraction:.2f}."
                ),
            )

        if (decision.action == Action.BUY
                and self.rules.min_buy_size > 0.0
                and decision.size < self.rules.min_buy_size):
            return Violation(
                rule="min_buy_size",
                explanation=(
                    f"You returned BUY size={decision.size:.2f} but your minimum "
                    f"buy size is {self.rules.min_buy_size:.2f} — your philosophy "
                    f"forbids nibbling. Either commit to BUY size >= "
                    f"{self.rules.min_buy_size:.2f} or HOLD."
                ),
            )

        if (decision.action == Action.BUY
                and self.rules.cooldown_after_loss_days > 0
                and portfolio.last_loss_date is not None):
            from datetime import timedelta
            days_since_loss = (today - portfolio.last_loss_date).days
            if days_since_loss < self.rules.cooldown_after_loss_days:
                wait = self.rules.cooldown_after_loss_days - days_since_loss
                return Violation(
                    rule="cooldown_after_loss_days",
                    explanation=(
                        f"You attempted to BUY only {days_since_loss} day(s) after a "
                        f"losing close on {portfolio.last_loss_date}. Your cooldown "
                        f"requires {self.rules.cooldown_after_loss_days} days — wait "
                        f"another {wait} day(s) before re-entering. HOLD instead."
                    ),
                )

        return None
