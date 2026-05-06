"""Chief Strategist synthesis panel.

Renders the Recommendation returned by SynthesisAgent in a visually distinct
right-side card with entry/exit, signals to watch, caveats, and rationale.
"""
from __future__ import annotations

import streamlit as st

from sim.schemas import Recommendation


def render_synthesis_panel(rec: Recommendation) -> None:
    st.markdown("### Chief Strategist Recommendation")

    # Entry / Exit as a two-column metric block.
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            "<div style='background:#F0FDF4; border-left:4px solid #16A34A; "
            "border-radius:0 8px 8px 0; padding:10px 14px'>"
            "<div style='font-size:0.75rem; font-weight:600; color:#16A34A; "
            "text-transform:uppercase; letter-spacing:0.05em'>Entry</div>"
            f"<div style='font-size:0.92rem; margin-top:4px'>{rec.entry}</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            "<div style='background:#FEF2F2; border-left:4px solid #DC2626; "
            "border-radius:0 8px 8px 0; padding:10px 14px'>"
            "<div style='font-size:0.75rem; font-weight:600; color:#DC2626; "
            "text-transform:uppercase; letter-spacing:0.05em'>Exit</div>"
            f"<div style='font-size:0.92rem; margin-top:4px'>{rec.exit}</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin-top:14px'></div>", unsafe_allow_html=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("**Watch for**")
        for item in rec.watch_for:
            st.markdown(f"- {item}")
    with col_d:
        st.markdown("**Caveats**")
        for item in rec.caveats:
            st.markdown(f"- {item}")

    st.markdown(
        "<div style='background:#F8FAFC; border:1px solid #E2E8F0; "
        "border-radius:8px; padding:12px 16px; margin-top:14px'>"
        "<div style='font-size:0.75rem; font-weight:600; color:#64748B; "
        "text-transform:uppercase; margin-bottom:6px'>Rationale</div>"
        f"<div style='font-size:0.93rem; line-height:1.6; color:#1E293B'>{rec.rationale}</div>"
        "</div>",
        unsafe_allow_html=True,
    )
