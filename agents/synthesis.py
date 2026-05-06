"""Chief Strategist synthesis agent.

Reads:
  - all N BacktestResults (metrics + representative decisions + trades)
  - the full DebateTranscript
  - optional user-supplied context (horizon, risk tolerance, capital)

Returns a Recommendation Pydantic object.
"""
from __future__ import annotations

from infra.llm_client import LLMClient
from infra.logger import RunLogger
from sim.schemas import BacktestResult, DebateTranscript, Recommendation


_SYSTEM_PROMPT = """You are the Chief Investment Strategist — a neutral, rigorous analyst who synthesises the outputs of five specialist investors and their debate.

Your job:
1. Weigh the evidence from all five agents' backtests.
2. Distil the debate into actionable signals.
3. Produce a concise Recommendation with concrete entry/exit guidance and a clear rationale.

Rules:
- Never favour one persona just because they had the highest return — reward risk-adjusted performance.
- Always surface disagreements among the agents as explicit caveats.
- Be specific: cite metrics, price levels, or time windows.
- Rationale must be ≤150 words."""


def _build_user_message(
    results: list[BacktestResult],
    transcript: DebateTranscript,
    user_context: str,
) -> str:
    agent_block = _format_agent_summaries(results)
    debate_block = _format_transcript(transcript)
    context_line = f"\nUSER CONTEXT:\n{user_context}\n" if user_context else ""

    return (
        f"TICKER: {transcript.ticker}\n\n"
        f"BACKTEST SUMMARIES:\n{agent_block}\n\n"
        f"DEBATE TRANSCRIPT:\n{debate_block}\n"
        f"{context_line}\n"
        f"Produce a Recommendation JSON with:\n"
        f"  entry:      when/how to enter (one sentence)\n"
        f"  exit:       when/how to exit (one sentence)\n"
        f"  watch_for:  2-4 signals / events to monitor\n"
        f"  caveats:    2-4 risks flagged by any agent or the debate\n"
        f"  rationale:  synthesising paragraph (≤150 words)"
    )


def _format_agent_summaries(results: list[BacktestResult]) -> str:
    lines = []
    for r in sorted(results, key=lambda x: x.metrics.total_return, reverse=True):
        m = r.metrics
        last_decision = ""
        if r.decisions:
            d = r.decisions[-1]
            last_decision = (
                f"  last_decision: {d.sim_date}  {d.decision.action.value}"
                f"  conviction={d.decision.conviction:.2f}"
            )
        lines.append(
            f"  {r.agent:<12} return={m.total_return*100:+.1f}%  "
            f"sharpe={m.sharpe:.2f}  max_dd={m.max_drawdown*100:.1f}%  "
            f"trades={m.num_trades}  win_rate={m.win_rate*100:.0f}%"
            + (f"\n{last_decision}" if last_decision else "")
        )
    return "\n".join(lines)


def _format_transcript(transcript: DebateTranscript) -> str:
    if not transcript.turns:
        return "  (no debate)"
    lines = []
    current_round = 0
    for turn in transcript.turns:
        if turn.round != current_round:
            current_round = turn.round
            label = {1: "ROUND 1 — CRITIQUE", 2: "ROUND 2 — REBUTTAL",
                     3: "ROUND 3 — CLOSING"}.get(current_round, f"ROUND {current_round}")
            lines.append(f"\n  {label}")
        target_str = f" → {turn.target}" if turn.target else ""
        lines.append(f"  [{turn.speaker}{target_str}] {turn.claim}")
    return "\n".join(lines)


class SynthesisAgent:
    def __init__(self, llm: LLMClient, logger: RunLogger | None = None) -> None:
        self.llm = llm
        self.logger = logger

    def synthesise(
        self,
        results: list[BacktestResult],
        transcript: DebateTranscript,
        user_context: str = "",
    ) -> Recommendation:
        user = _build_user_message(results, transcript, user_context)
        rec = self.llm.structured(
            role="synthesis",
            system=_SYSTEM_PROMPT,
            user=user,
            schema=Recommendation,
        )
        if self.logger:
            self.logger.event(
                "synthesis_complete",
                component="synthesis",
                payload={
                    "watch_for_n": len(rec.watch_for),
                    "caveats_n": len(rec.caveats),
                    "rationale_len": len(rec.rationale),
                },
            )
        return rec
