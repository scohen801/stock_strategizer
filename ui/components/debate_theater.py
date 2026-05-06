"""Debate theater component.

Renders the DebateTranscript as a chat-like UI with:
  - Round banners separating the three phases
  - Persona-colored speaker badges
  - Citation chips that can be clicked to jump to a date / metric

Because Streamlit doesn't support native click events on HTML chips, we
expose citation metadata in an expander and show a st.selectbox to let the
user jump to a cited date.  The selected date is written into
`st.session_state.debate_jump_date` so the hero chart can react to it.
"""
from __future__ import annotations

import streamlit as st

from sim.schemas import Citation, DebateTurn, DebateTranscript
from ui.theme import color_for, label_for

_ROUND_LABELS = {
    1: "Round 1 — Critique",
    2: "Round 2 — Rebuttal",
    3: "Round 3 — Closing Statements",
}


def render_debate_theater(transcript: DebateTranscript) -> None:
    st.markdown("### Debate Theater")

    if not transcript.turns:
        st.info("No debate turns to display.")
        return

    # Collect all unique dated citations across the whole transcript so we
    # can offer a "jump to date" widget at the top.
    dated_citations: list[tuple[str, str]] = []  # (label, iso_date)
    for turn in transcript.turns:
        for c in turn.citations:
            if c.sim_date:
                dated_citations.append((c.label or c.sim_date, c.sim_date))

    if dated_citations:
        unique = list(dict.fromkeys(dated_citations))  # deduplicate, preserve order
        options = ["(select a cited date)"] + [lbl for lbl, _ in unique]
        choice = st.selectbox(
            "Jump to cited date",
            options=options,
            key="debate_date_jump_select",
        )
        if choice != "(select a cited date)":
            chosen_date = next(
                (d for lbl, d in unique if lbl == choice), None
            )
            if chosen_date:
                st.session_state.debate_jump_date = chosen_date

    current_round = 0
    for turn in transcript.turns:
        if turn.round != current_round:
            current_round = turn.round
            st.markdown(
                f"<div style='text-align:center; font-size:0.78rem; "
                f"font-weight:600; color:#6B7280; margin:16px 0 8px'>"
                f"── {_ROUND_LABELS.get(current_round, f'Round {current_round}')} ──"
                f"</div>",
                unsafe_allow_html=True,
            )
        _render_turn(turn)


def _render_turn(turn: DebateTurn) -> None:
    color = color_for(turn.speaker)
    label = label_for(turn.speaker)
    initial = turn.speaker[0].upper() if turn.speaker else "?"
    target_html = (
        f"<span style='font-size:0.75rem; color:#9CA3AF'>→ {label_for(turn.target)}</span> "
        if turn.target else ""
    )

    citation_chips_html = ""
    if turn.citations:
        chips = []
        for c in turn.citations:
            chip_label = c.label or c.sim_date or c.metric or "ref"
            chip_color = color_for(c.agent) if c.agent else "#6B7280"
            chips.append(
                f"<span style='display:inline-block; background:{chip_color}22; "
                f"border:1px solid {chip_color}66; border-radius:12px; "
                f"padding:1px 8px; font-size:0.72rem; color:{chip_color}; "
                f"margin:2px 2px 0 0'>{chip_label}</span>"
            )
        citation_chips_html = (
            f"<div style='margin-top:6px'>{''.join(chips)}</div>"
        )

    st.markdown(
        f"""
        <div style='display:flex; gap:10px; align-items:flex-start;
                    margin-bottom:10px'>
          <div style='flex-shrink:0; width:34px; height:34px; border-radius:50%;
                      background:{color}; color:white; display:flex;
                      align-items:center; justify-content:center;
                      font-weight:700; font-size:0.9rem'>{initial}</div>
          <div style='flex:1; background:#F9FAFB; border:1px solid #E5E7EB;
                      border-left:3px solid {color}; border-radius:0 8px 8px 0;
                      padding:8px 12px'>
            <div style='font-weight:600; font-size:0.85rem; margin-bottom:2px'>
              {label} {target_html}
            </div>
            <div style='font-size:0.92rem; line-height:1.5; color:#1F2937'>
              {turn.claim}
            </div>
            {citation_chips_html}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
