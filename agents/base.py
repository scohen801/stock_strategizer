"""BaseAgent: load persona YAML, build prompt context from MarketView +
Portfolio state, call LLM (structured output), enforce hard rules with re-prompt
loop, return final Decision.

Implements the orchestrator's Strategy protocol so it slots into the existing
backtest loop without a single change to backtest.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from infra.config import REPO_ROOT
from infra.llm_client import LLMClient
from infra.logger import RunLogger
from infra.rag import RAGStore
from sim.market_view import MarketView
from sim.portfolio import Portfolio
from sim.rule_enforcer import PersonaRules, RuleEnforcer, Violation
from sim.schemas import Action, Decision


MAX_RE_PROMPTS = 2
RAG_TOP_K = 3
NEWS_LOOKBACK_DAYS = 14
NEWS_MAX_ITEMS = 6


@dataclass
class PersonaConfig:
    name: str
    display_name: str
    color: str
    system_prompt: str
    rules: PersonaRules
    rag_collection: str = ""
    cadence: str = "weekly"

    @classmethod
    def load(cls, name: str) -> "PersonaConfig":
        path = REPO_ROOT / "config" / "personas" / f"{name}.yaml"
        with path.open() as f:
            raw = yaml.safe_load(f)
        return cls(
            name=raw["name"],
            display_name=raw.get("display_name", raw["name"].title()),
            color=raw.get("color", "#9CA3AF"),
            system_prompt=raw["system_prompt"],
            rules=PersonaRules.from_yaml(raw.get("rules")),
            rag_collection=raw.get("rag_collection", ""),
            cadence=raw.get("cadence", "weekly"),
        )


class LLMAgent:
    """An LLM-backed agent that satisfies the Strategy protocol."""

    def __init__(
        self,
        persona_name: str,
        llm: LLMClient,
        logger: RunLogger | None = None,
        rag: RAGStore | None = None,
    ) -> None:
        self.persona = PersonaConfig.load(persona_name)
        self.llm = llm
        self.logger = logger
        self.rag = rag
        self.enforcer = RuleEnforcer(self.persona.rules)
        # Last-decision metadata for the UI / judge.
        self.violations: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self.persona.name

    def decide(self, view: MarketView, portfolio: Portfolio) -> Decision:
        today = view.as_of
        base_user = self._build_user_message(view, portfolio)

        violation_note = ""
        for attempt in range(MAX_RE_PROMPTS + 1):
            user_msg = base_user if not violation_note else f"{base_user}\n\nRULE VIOLATION ON YOUR PRIOR ATTEMPT:\n{violation_note}\n\nIssue a NEW Decision that obeys the rule."
            try:
                decision = self.llm.structured(
                    role="persona",
                    system=self.persona.system_prompt,
                    user=user_msg,
                    schema=Decision,
                    agent=self.name,
                    sim_date=str(today),
                )
            except Exception as e:
                self._log("agent_llm_error", level="ERROR", sim_date=str(today),
                          payload={"type": type(e).__name__, "msg": str(e)})
                # Fail safe: HOLD.
                return Decision(action=Action.HOLD, size=0.0, conviction=0.0,
                                rationale=f"LLM error: {e}")

            v = self.enforcer.check(decision, portfolio, today)
            if v is None:
                return decision

            self.violations.append({
                "sim_date": str(today),
                "attempt": attempt,
                "rule": v.rule,
                "decision": decision.model_dump(mode="json"),
            })
            self._log("rule_violation", sim_date=str(today),
                      payload={"rule": v.rule, "attempt": attempt,
                               "decision": decision.model_dump(mode="json")})
            violation_note = v.explanation

        # Out of retries -> force HOLD and log.
        self._log("forced_hold", level="WARNING", sim_date=str(today),
                  payload={"reason": "max_re_prompts_exceeded"})
        return Decision(
            action=Action.HOLD, size=0.0, conviction=0.0,
            rationale=f"Forced HOLD after {MAX_RE_PROMPTS+1} rule violations.",
        )

    # -- prompt construction ------------------------------------------------

    def _build_user_message(self, view: MarketView, portfolio: Portfolio) -> str:
        prices_df = view.prices()
        last_close = view.latest_close()
        recent = prices_df.tail(30)

        if not recent.empty:
            r_first = float(recent["close"].iloc[0])
            r_last = float(recent["close"].iloc[-1])
            recent_pct = (r_last / r_first - 1.0) * 100.0 if r_first > 0 else 0.0
            recent_high = float(recent["high"].max())
            recent_low = float(recent["low"].min())
            recent_summary = (
                f"Last 30 trading days: open {r_first:.2f}, last {r_last:.2f} "
                f"({recent_pct:+.2f}%), high {recent_high:.2f}, low {recent_low:.2f}."
            )
        else:
            recent_summary = "No recent price history available."

        # Long-window context (full window so far).
        if not prices_df.empty:
            full_first = float(prices_df["close"].iloc[0])
            window_pct = (last_close / full_first - 1.0) * 100.0 if full_first > 0 else 0.0
            window_summary = (
                f"Full window: open {full_first:.2f}, current {last_close:.2f} "
                f"({window_pct:+.2f}%), {len(prices_df)} bars."
            )
        else:
            window_summary = "No price history."

        held_days = portfolio.open_holding_days(view.as_of) if portfolio.shares > 0 else 0
        equity = portfolio.equity(last_close or 0.0)

        rag_block = self._rag_context(recent_summary)
        news_block = self._news_context(view)

        return (
            f"DATE: {view.as_of.isoformat()}\n"
            f"TICKER: {view.ticker}\n"
            f"CURRENT PRICE: {last_close:.2f}\n\n"
            f"PORTFOLIO STATE:\n"
            f"  cash:   ${portfolio.cash:,.2f}\n"
            f"  shares: {portfolio.shares:.4f}\n"
            f"  equity: ${equity:,.2f}\n"
            f"  open position holding days: {held_days}\n"
            f"  min holding period (your rule): {self.persona.rules.min_holding_days} days\n\n"
            f"PRICE CONTEXT:\n  {recent_summary}\n  {window_summary}\n"
            f"{news_block}"
            f"{rag_block}"
            f"\nDecide: BUY, SELL, or HOLD. Size 0..1 (fraction of cash for BUY, "
            f"fraction of position for SELL). Be decisive. Cite numbers (and "
            f"specific headlines if relevant) in your rationale and stay true "
            f"to your stated philosophy."
        )

    def _news_context(self, view: MarketView) -> str:
        """Format the most recent news headlines for the prompt. Returns ''
        if the MarketView has no news cache attached or the ticker is empty."""
        try:
            df = view.recent_news(days_back=NEWS_LOOKBACK_DAYS, max_items=NEWS_MAX_ITEMS)
        except Exception:
            return ""
        if df.empty:
            return ""
        lines = []
        for _, r in df.iterrows():
            sm = (r["summary"] or "").strip()
            sm_clip = (sm[:140] + "...") if len(sm) > 140 else sm
            line = f"  [{r['date']}] [{r['source']}] {r['headline']}"
            if sm_clip:
                line += f" — {sm_clip}"
            lines.append(line)
        return (
            f"\nRECENT NEWS (last {NEWS_LOOKBACK_DAYS} days, top {len(df)}):\n"
            + "\n".join(lines) + "\n"
        )

    def _rag_context(self, query: str) -> str:
        """Pull top-k chunks from this persona's collection. Returns an empty
        string if RAG is disabled or the collection is empty (graceful degrade)."""
        if self.rag is None:
            return ""
        try:
            chunks = self.rag.query(self.persona.name, query, k=RAG_TOP_K)
        except Exception:
            return ""
        if not chunks:
            return ""
        body = "\n\n".join(f"[{c.source}]\n{c.text}" for c in chunks)
        return (
            "\nRELEVANT WISDOM FROM YOUR PRIOR WRITINGS "
            "(use these to ground your reasoning in your own philosophy):\n"
            f"{body}\n"
        )

    def _log(self, event: str, **kwargs) -> None:
        if self.logger:
            self.logger.event(event, component="agent", agent=self.name, **kwargs)
