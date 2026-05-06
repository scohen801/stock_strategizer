"""Persona colors + shared layout constants. Persona colors are defined now
even though only one strategy exists in M1, so M2/M3 don't have to invent them.
"""
from __future__ import annotations

PERSONA_COLORS: dict[str, str] = {
    "warren":    "#E8A33D",   # warm gold
    "cathie":    "#7F5AF0",   # electric purple
    "ray":       "#2EC4B6",   # teal
    "jim":       "#EF4444",   # alert red
    "reddit":    "#FF6B35",   # reddit orange
    # M1 placeholder strategy
    "sma_crossover": "#6EE7B7",
    "buy_and_hold":  "#94A3B8",
    "price":         "#1F2937",
}

PERSONA_LABELS: dict[str, str] = {
    "warren": "Warren (Value)",
    "cathie": "Cathie (Growth)",
    "ray":    "Ray (Risk-balanced)",
    "jim":    "Jim (Technicals)",
    "reddit": "Reddit (Sentiment)",
    "sma_crossover": "SMA Crossover",
    "buy_and_hold":  "Buy & Hold",
}


def color_for(agent: str) -> str:
    return PERSONA_COLORS.get(agent, "#9CA3AF")


def label_for(agent: str) -> str:
    return PERSONA_LABELS.get(agent, agent)
