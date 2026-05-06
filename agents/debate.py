"""Multi-round debate orchestrator.

Round 1 — Critique: every non-top agent critiques the top performer.
Round 2 — Rebuttal: the top performer responds to each critique; every other
          agent may also rebutt the agent that critiqued them.
Round 3 — Closing: each agent delivers a one-sentence closing statement.

Each turn is a structured LLM call returning a DebateTurn. Citations are
validated post-parse: unknown agents or unparseable dates are replaced with
empty fields so a bad citation never crashes the UI.
"""
from __future__ import annotations

from datetime import date as _date
from typing import Sequence

from agents.base import PersonaConfig
from infra.llm_client import LLMClient
from infra.logger import RunLogger
from sim.schemas import (
    Action, BacktestResult, Citation, DebateTurn, DebateTranscript,
)


_SYSTEM_PROMPT = """You are {display_name}, an opinionated investment persona participating in a structured debate about a recent backtest.

Your philosophy: {system_prompt}

You are comparing your own backtest performance against the other agents.
Speak in first person. Be specific: cite exact dates, metrics, and decisions.
Keep each response under 120 words. Be provocative but grounded."""


_CRITIQUE_PROMPT = """ROUND 1 — CRITIQUE.

The top-performing agent this backtest was {top_name} ({top_return:+.1f}% return, Sharpe {top_sharpe:.2f}).

Here is a summary of every agent's results:
{agent_summaries}

Your task: critique {top_name}'s performance from YOUR investment philosophy's perspective.
  - What did they do right that you would NOT do (and why)?
  - What risks did they take that you consider unacceptable?
  - Cite at least one specific date or metric.

Respond with a single DebateTurn JSON.
  speaker: "{name}"
  target: "{top_name}"
  round: 1
  claim: (your critique)
  citations: (list of Citation objects supporting your claim)"""


_REBUTTAL_PROMPT = """ROUND 2 — REBUTTAL.

{top_name}, you are the top performer being critiqued. Below are the critiques from the other agents:

{critiques}

Respond to the critique from {critic_name}. Defend your approach, acknowledge any valid points, and counter with evidence.
  speaker: "{top_name}"
  target: "{critic_name}"
  round: 2
  claim: (your rebuttal)
  citations: (supporting evidence)"""


_PEER_REBUTTAL_PROMPT = """ROUND 2 — PEER REBUTTAL.

You are {name}. In Round 1 you critiqued {top_name}. Now {top_name} has rebutted your critique.
Below is their rebuttal to you:

"{rebuttal_claim}"

Push back briefly — one to two sentences. Or, if their point is valid, concede gracefully.
  speaker: "{name}"
  target: "{top_name}"
  round: 2"""


_CLOSING_PROMPT = """ROUND 3 — CLOSING STATEMENT.

You are {display_name}. The debate is ending. Deliver your closing statement.
  - In ONE sentence: what is your bottom-line verdict on this ticker going forward?
  - Optionally cite one metric or event.
  speaker: "{name}"
  target: ""
  round: 3"""


class DebateOrchestrator:
    """Runs a 3-round debate among N LLM agents who have completed a backtest."""

    def __init__(
        self,
        personas: Sequence[PersonaConfig],
        results: Sequence[BacktestResult],
        llm: LLMClient,
        ticker: str,
        logger: RunLogger | None = None,
    ) -> None:
        self.personas = list(personas)
        self.results = list(results)
        self.llm = llm
        self.ticker = ticker
        self.logger = logger
        self._by_name: dict[str, BacktestResult] = {r.agent: r for r in results}
        self._persona_by_name: dict[str, PersonaConfig] = {p.name: p for p in personas}
        self._known_agents = {p.name for p in personas}
        self._known_dates: set[str] = {
            d.sim_date.isoformat()
            for r in results
            for d in r.decisions
        }

    # ------------------------------------------------------------------

    def run(self) -> DebateTranscript:
        transcript = DebateTranscript(ticker=self.ticker)

        top = max(self.results, key=lambda r: r.metrics.total_return)
        non_top = [r for r in self.results if r.agent != top.agent]
        agent_summaries = _format_agent_summaries(self.results)

        # Round 1: all non-top agents critique the leader.
        round1_turns: dict[str, DebateTurn] = {}
        for r in non_top:
            persona = self._persona_by_name.get(r.agent)
            if persona is None:
                continue
            turn = self._call(
                role="debate",
                system=_SYSTEM_PROMPT.format(
                    display_name=persona.display_name,
                    system_prompt=persona.system_prompt,
                    name=persona.name,
                ),
                user=_CRITIQUE_PROMPT.format(
                    top_name=top.agent,
                    top_return=top.metrics.total_return * 100,
                    top_sharpe=top.metrics.sharpe,
                    agent_summaries=agent_summaries,
                    name=persona.name,
                ),
                speaker=persona.name,
                expected_round=1,
                target=top.agent,
            )
            round1_turns[persona.name] = turn
            transcript.turns.append(turn)

        # Round 2: top agent rebuts each critique; each critic may counter.
        top_persona = self._persona_by_name.get(top.agent)
        critiques_text = "\n\n".join(
            f"[{name}]: {t.claim}" for name, t in round1_turns.items()
        )
        for critic_name, critic_turn in round1_turns.items():
            if top_persona is None:
                break
            rebuttal = self._call(
                role="debate",
                system=_SYSTEM_PROMPT.format(
                    display_name=top_persona.display_name,
                    system_prompt=top_persona.system_prompt,
                    name=top_persona.name,
                ),
                user=_REBUTTAL_PROMPT.format(
                    top_name=top.agent,
                    critiques=critiques_text,
                    critic_name=critic_name,
                ),
                speaker=top.agent,
                expected_round=2,
                target=critic_name,
            )
            transcript.turns.append(rebuttal)

            # Critic counter-rebuts.
            critic_persona = self._persona_by_name.get(critic_name)
            if critic_persona is None:
                continue
            counter = self._call(
                role="debate",
                system=_SYSTEM_PROMPT.format(
                    display_name=critic_persona.display_name,
                    system_prompt=critic_persona.system_prompt,
                    name=critic_persona.name,
                ),
                user=_PEER_REBUTTAL_PROMPT.format(
                    name=critic_name,
                    top_name=top.agent,
                    rebuttal_claim=rebuttal.claim,
                ),
                speaker=critic_name,
                expected_round=2,
                target=top.agent,
            )
            transcript.turns.append(counter)

        # Round 3: everyone closes.
        for r in self.results:
            persona = self._persona_by_name.get(r.agent)
            if persona is None:
                continue
            closing = self._call(
                role="debate",
                system=_SYSTEM_PROMPT.format(
                    display_name=persona.display_name,
                    system_prompt=persona.system_prompt,
                    name=persona.name,
                ),
                user=_CLOSING_PROMPT.format(
                    display_name=persona.display_name,
                    name=persona.name,
                ),
                speaker=persona.name,
                expected_round=3,
                target="",
            )
            transcript.turns.append(closing)

        return transcript

    # ------------------------------------------------------------------

    def _call(
        self,
        role: str,
        system: str,
        user: str,
        speaker: str,
        expected_round: int,
        target: str,
    ) -> DebateTurn:
        try:
            turn = self.llm.structured(
                role=role,
                system=system,
                user=user,
                schema=DebateTurn,
                agent=speaker,
            )
        except Exception as e:
            if self.logger:
                self.logger.event("debate_llm_error", component="debate",
                                  agent=speaker, level="WARNING",
                                  payload={"msg": str(e)})
            turn = DebateTurn(
                round=expected_round,
                speaker=speaker,
                target=target,
                claim="(no response)",
                citations=[],
            )

        # Normalise fields that the LLM might fill in incorrectly.
        turn.round = expected_round
        turn.speaker = speaker
        if not turn.target:
            turn.target = target
        turn.citations = self._sanitise_citations(turn.citations)

        if self.logger:
            self.logger.event(
                "debate_turn",
                component="debate",
                agent=speaker,
                payload={
                    "round": expected_round,
                    "target": turn.target,
                    "claim_len": len(turn.claim),
                    "citations": len(turn.citations),
                },
            )
        return turn

    def _sanitise_citations(self, citations: list[Citation]) -> list[Citation]:
        """Drop citations whose agent/date can't be validated; fill label."""
        clean: list[Citation] = []
        for c in citations:
            if c.agent and c.agent not in self._known_agents:
                c.agent = ""
            if c.sim_date and c.sim_date not in self._known_dates:
                c.sim_date = ""
            if not c.label:
                parts = [p for p in (c.agent, c.sim_date, c.metric) if p]
                c.label = " · ".join(parts) if parts else "ref"
            clean.append(c)
        return clean


# ---------------------------------------------------------------------------

def _format_agent_summaries(results: Sequence[BacktestResult]) -> str:
    lines = []
    for r in sorted(results, key=lambda x: x.metrics.total_return, reverse=True):
        m = r.metrics
        lines.append(
            f"  {r.agent:<12} return={m.total_return*100:+.1f}%  "
            f"sharpe={m.sharpe:.2f}  max_dd={m.max_drawdown*100:.1f}%  "
            f"trades={m.num_trades}"
        )
    return "\n".join(lines)
