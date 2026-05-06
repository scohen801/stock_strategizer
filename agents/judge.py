"""LLM judge: scores how faithful an agent's actions were to its stated
philosophy. One call per agent per backtest.

The judge sees:
  - the persona's full system prompt + hard rules
  - a sample of decisions (first few, last few, plus all actionable BUY/SELL)
  - all trades with PnL
  - top-line metrics

It returns a JudgeScore with score 0-100, a rationale, and cited decisions
(both philosophy-aligned and philosophy-violating examples).
"""
from __future__ import annotations

from typing import Sequence

from agents.base import PersonaConfig
from infra.llm_client import LLMClient
from infra.logger import RunLogger
from sim.schemas import Action, BacktestResult, DecisionRecord, JudgeScore, Trade


SYSTEM_PROMPT = """You are a strict philosophy-adherence judge for an AI investment persona.
You will be given a persona's stated philosophy and a sample of the actions
they took during a backtest. Your job is to score, on a scale 0-100, how
faithfully the persona's decisions reflect their stated philosophy.

Scoring rubric (be calibrated, not generous):
  90-100: Every decision is clearly grounded in the philosophy. Rationales
          reference the philosophy explicitly. No drift.
  70-89:  Mostly aligned. A few decisions feel philosophy-neutral or
          generic, but no contradictions.
  50-69:  Mixed. Some decisions clearly contradict stated principles.
  30-49:  Frequent contradiction. The persona seems to ignore its own rules.
  0-29:   Almost no relationship between actions and stated philosophy.

You MUST cite specific decision dates in your high_adherence_examples and
low_adherence_examples lists. Each citation needs the sim_date and a 1-2
sentence critique referencing the philosophy point being honored or violated.

Be honest. Penalize panic-driven SELLs by Warren. Penalize nibble-sized BUYs by
Cathie. Penalize overly large positions by Ray. Penalize hesitation by Reddit.
Reward decisions whose rationale field cites the persona's actual principles."""


class JudgeAgent:
    def __init__(self, llm: LLMClient, logger: RunLogger | None = None) -> None:
        self.llm = llm
        self.logger = logger

    def score(self, persona: PersonaConfig, result: BacktestResult) -> JudgeScore:
        user = _build_user_message(persona, result)
        score = self.llm.structured(
            role="judge",
            system=SYSTEM_PROMPT,
            user=user,
            schema=JudgeScore,
            agent=persona.name,
        )
        if self.logger:
            self.logger.event(
                "judge_score", component="judge", agent=persona.name,
                payload={"score": score.score,
                         "high_n": len(score.high_adherence_examples),
                         "low_n": len(score.low_adherence_examples)},
            )
        return score


def _build_user_message(persona: PersonaConfig, result: BacktestResult) -> str:
    decisions_sample = _sample_decisions(result.decisions, max_keep=20)
    decisions_text = "\n".join(
        f"  {d.sim_date.isoformat()}  {d.decision.action.value:<4} "
        f"size={d.decision.size:.2f} conviction={d.decision.conviction:.2f}\n"
        f"      rationale: {d.decision.rationale}"
        for d in decisions_sample
    ) or "  (no decisions recorded)"

    trades_text = "\n".join(
        f"  {t.fill_date.isoformat()}  {t.side.value:<4} qty={t.qty:.2f} "
        f"price=${t.price:.2f}"
        for t in result.trades
    ) or "  (no trades executed)"

    rules = persona.rules
    rules_text = (
        f"  min_holding_days: {rules.min_holding_days}\n"
        f"  max_position_fraction: {rules.max_position_fraction}\n"
        f"  min_buy_size: {rules.min_buy_size}\n"
        f"  cooldown_after_loss_days: {rules.cooldown_after_loss_days}\n"
        f"  forbid_action: {rules.forbid_action or 'none'}"
    )

    m = result.metrics
    metrics_text = (
        f"  total_return: {m.total_return*100:+.2f}%\n"
        f"  sharpe: {m.sharpe:.2f}\n"
        f"  max_drawdown: {m.max_drawdown*100:.2f}%\n"
        f"  win_rate: {m.win_rate*100:.1f}%  num_trades: {m.num_trades}\n"
        f"  avg_holding_days: {m.avg_holding_days:.1f}"
    )

    return (
        f"PERSONA: {persona.display_name} ({persona.name})\n\n"
        f"PHILOSOPHY (system prompt):\n{persona.system_prompt}\n\n"
        f"HARD RULES:\n{rules_text}\n\n"
        f"BACKTEST METRICS:\n{metrics_text}\n\n"
        f"TRADES EXECUTED:\n{trades_text}\n\n"
        f"DECISIONS SAMPLE ({len(decisions_sample)} of {len(result.decisions)}):\n"
        f"{decisions_text}\n\n"
        f"Score this persona's adherence and cite specific decision dates."
    )


def _sample_decisions(
    decisions: Sequence[DecisionRecord],
    max_keep: int = 20,
) -> list[DecisionRecord]:
    """Return all actionable decisions (BUY/SELL) plus a few HOLDs sprinkled in,
    capped at `max_keep` chronologically."""
    if not decisions:
        return []
    actionable = [d for d in decisions if d.decision.action != Action.HOLD]
    holds = [d for d in decisions if d.decision.action == Action.HOLD]
    keep = list(actionable)
    if len(keep) < max_keep and holds:
        # Take evenly-spaced HOLDs to fill remaining budget.
        gap = max(1, len(holds) // max(1, max_keep - len(keep)))
        keep.extend(holds[::gap])
    keep.sort(key=lambda d: d.sim_date)
    return keep[:max_keep]
