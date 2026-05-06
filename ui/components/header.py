"""Top-of-page input row. Returns the user's selections."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import streamlit as st

from infra.config import Settings


STRATEGY_OPTIONS = {
    "All 5 personas (parallel)":   "all_personas",
    "Warren (LLM, value)":         "warren",
    "SMA Crossover (rule-based)":  "sma_crossover",
}


@dataclass
class HeaderInputs:
    ticker: str
    start: date
    end: date
    capital: float
    cadence: str
    strategy: str            # "sma_crossover" | "warren"
    run_clicked: bool


def render_header(settings: Settings) -> HeaderInputs:
    st.markdown("### Stock Strategizer")
    cols = st.columns([1.2, 1, 1, 1, 1, 1.4, 1])
    with cols[0]:
        ticker = st.text_input("Ticker", value=settings.defaults.default_ticker).strip().upper()
    with cols[1]:
        start = st.date_input(
            "Start", value=datetime.fromisoformat(settings.defaults.default_start).date()
        )
    with cols[2]:
        end = st.date_input(
            "End", value=datetime.fromisoformat(settings.defaults.default_end).date()
        )
    with cols[3]:
        capital = st.number_input(
            "Capital ($)",
            min_value=100.0,
            value=float(settings.defaults.starting_capital),
            step=1000.0,
            format="%.2f",
        )
    with cols[4]:
        cadence = st.selectbox(
            "Cadence",
            options=["weekly", "daily"],
            index=0 if settings.defaults.cadence == "weekly" else 1,
        )
    with cols[5]:
        strategy_label = st.selectbox(
            "Strategy", options=list(STRATEGY_OPTIONS.keys()), index=0,
        )
        strategy = STRATEGY_OPTIONS[strategy_label]
    with cols[6]:
        st.write("")
        st.write("")
        run_clicked = st.button("Run backtest", type="primary", use_container_width=True)

    return HeaderInputs(
        ticker=ticker, start=start, end=end,
        capital=float(capital), cadence=cadence,
        strategy=strategy, run_clicked=run_clicked,
    )
