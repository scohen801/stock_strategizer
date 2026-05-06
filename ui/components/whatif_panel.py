"""What-if panel.

Lets the user pick one LLM persona and mutate a single rule parameter,
then re-run that agent and overlay the original vs. mutated equity curves.

The panel is self-contained: it calls run_backtest internally and renders
the Plotly overlay chart + delta metrics.
"""
from __future__ import annotations

import copy
import dataclasses

import plotly.graph_objects as go
import streamlit as st

from agents.base import LLMAgent, PersonaConfig
from infra.llm_client import LLMClient
from orchestrator.backtest import run_backtest
from orchestrator.run_context import RunContext
from sim.rule_enforcer import PersonaRules
from sim.schemas import BacktestResult, MultiBacktestResult
from ui.theme import color_for, label_for

_PERSONA_NAMES = ["warren", "cathie", "ray", "jim", "reddit"]

_RULE_LABELS = {
    "min_holding_days": "Min Holding Days",
    "max_position_fraction": "Max Position Fraction",
    "min_buy_size": "Min Buy Size",
    "cooldown_after_loss_days": "Cooldown After Loss (days)",
}


def render_whatif_panel(
    multi: MultiBacktestResult,
    llm: LLMClient,
    ctx: RunContext,
) -> None:
    st.markdown("### What-If Analysis")
    st.caption(
        "Pick an agent, mutate one rule parameter, and re-run to see how the "
        "strategy would have behaved with a different constraint."
    )

    agent_options = [r.agent for r in multi.results if r.agent in _PERSONA_NAMES]
    if not agent_options:
        st.info("What-if requires at least one LLM persona result.")
        return

    col_a, col_b, col_c = st.columns([2, 2, 2])
    with col_a:
        chosen_agent = st.selectbox(
            "Agent", agent_options, format_func=label_for, key="whatif_agent"
        )
    with col_b:
        rule_key = st.selectbox(
            "Rule to mutate", list(_RULE_LABELS.keys()),
            format_func=lambda k: _RULE_LABELS[k],
            key="whatif_rule",
        )

    original_result = multi.by_agent().get(chosen_agent)
    if original_result is None:
        return

    # Load base rules to show current value.
    base_persona = PersonaConfig.load(chosen_agent)
    current_val = getattr(base_persona.rules, rule_key)

    with col_c:
        if rule_key in ("min_holding_days", "cooldown_after_loss_days"):
            new_val = st.number_input(
                f"New value (current: {current_val})",
                min_value=0, max_value=365, value=int(current_val),
                step=1, key="whatif_val",
            )
        else:
            new_val = st.number_input(
                f"New value (current: {current_val:.2f})",
                min_value=0.0, max_value=1.0, value=float(current_val),
                step=0.05, format="%.2f", key="whatif_val",
            )

    run_whatif = st.button("Run What-If", key="btn_whatif")

    if run_whatif:
        if new_val == current_val:
            st.warning("New value is the same as current — nothing to compare.")
            return

        # Build a mutated PersonaConfig (don't mutate the original).
        mutated_rules = dataclasses.replace(
            base_persona.rules, **{rule_key: type(current_val)(new_val)}
        )
        mutated_persona = PersonaConfig(
            name=chosen_agent,
            display_name=f"{base_persona.display_name} (what-if)",
            color=base_persona.color,
            system_prompt=base_persona.system_prompt,
            rules=mutated_rules,
            rag_collection=base_persona.rag_collection,
            cadence=base_persona.cadence,
        )

        # Wrap in an agent that uses the mutated rules.
        class _MutatedAgent(LLMAgent):
            """Same as the base agent but with overridden persona rules."""

        mutated_agent = _MutatedAgent(
            persona_name=chosen_agent, llm=llm,
        )
        # Override the loaded persona with our mutation.
        object.__setattr__(mutated_agent, "persona", mutated_persona)
        from sim.rule_enforcer import RuleEnforcer
        object.__setattr__(mutated_agent, "enforcer", RuleEnforcer(mutated_rules))

        with st.spinner(f"Running what-if for {label_for(chosen_agent)}…"):
            try:
                whatif_result = run_backtest(
                    ctx=ctx,
                    ticker=multi.ticker,
                    start=multi.start.isoformat(),
                    end=multi.end.isoformat(),
                    starting_capital=multi.starting_capital,
                    strategy=mutated_agent,
                    cadence=multi.cadence,
                    progress=lambda *a: None,
                )
                _render_comparison(original_result, whatif_result, chosen_agent,
                                   rule_key, current_val, new_val)
            except Exception as e:
                st.error(f"What-if run failed: {e}")


def _render_comparison(
    original: BacktestResult,
    whatif: BacktestResult,
    agent: str,
    rule_key: str,
    original_val,
    new_val,
) -> None:
    color = color_for(agent)
    label = label_for(agent)
    rule_label = _RULE_LABELS.get(rule_key, rule_key)

    st.markdown(f"#### {label}: {rule_label} · {original_val} → {new_val}")

    # Delta metrics.
    m_orig = original.metrics
    m_wi = whatif.metrics

    delta_ret = (m_wi.total_return - m_orig.total_return) * 100
    delta_sharpe = m_wi.sharpe - m_orig.sharpe
    delta_dd = (m_wi.max_drawdown - m_orig.max_drawdown) * 100

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Return (original)", f"{m_orig.total_return*100:+.2f}%",
               delta=f"{delta_ret:+.2f}%")
    mc2.metric("Sharpe (original)", f"{m_orig.sharpe:.2f}",
               delta=f"{delta_sharpe:+.2f}")
    mc3.metric("Max DD (original)", f"{m_orig.max_drawdown*100:.1f}%",
               delta=f"{delta_dd:+.2f}%")
    mc4.metric("Trades Δ", f"{m_wi.num_trades - m_orig.num_trades:+d}")

    # Overlay equity curves.
    fig = go.Figure()
    if original.equity_curve:
        fig.add_trace(go.Scatter(
            x=[s.date for s in original.equity_curve],
            y=[s.equity for s in original.equity_curve],
            name=f"{label} (original)",
            line=dict(color=color, width=2),
        ))
    if whatif.equity_curve:
        fig.add_trace(go.Scatter(
            x=[s.date for s in whatif.equity_curve],
            y=[s.equity for s in whatif.equity_curve],
            name=f"{label} (what-if: {rule_label}={new_val})",
            line=dict(color=color, width=2, dash="dash"),
        ))

    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_title=None, yaxis_title="Portfolio Value ($)",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)
