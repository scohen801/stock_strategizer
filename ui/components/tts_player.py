"""TTS audio player component.

Renders a browser-native <audio> element for the MP3 bytes returned by
LLMClient.tts(), alongside a segment-by-segment text transcript.

Streamlit's st.audio() handles the browser audio natively — no FFmpeg
dependency needed on the demo machine.
"""
from __future__ import annotations

import streamlit as st

from sim.schemas import NarrationScript


def render_tts_player(
    audio_bytes: bytes,
    script: NarrationScript | None = None,
) -> None:
    st.markdown("#### Narration Audio")
    st.audio(audio_bytes, format="audio/mp3")

    if script and script.segments:
        with st.expander("Script transcript", expanded=False):
            for seg in script.segments:
                em_marker = "⭐ " if seg.emphasis else ""
                st.markdown(
                    f"**{em_marker}{seg.sim_date}** — {seg.text}"
                )
