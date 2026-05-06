"""Streamlit entry point.

M1: rule-based SMA crossover backtester.
M2: + Warren LLM persona via OpenAI structured outputs (cached, deterministic).
M3: + All 5 personas (Warren / Cathie / Ray / Jim / Reddit) racing in parallel.
M6: + Debate mode (3-round LLM debate) + Chief Strategist synthesis recommendation.
M7: + Stress test (5 agents × historical regimes) + What-if (mutate one rule param).
M8: + Broadcaster narration script + TTS audio + day-by-day replay + highlight reel.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from agents.broadcaster import BroadcasterAgent
from agents.debate import DebateOrchestrator
from agents.judge import JudgeAgent
from agents.personas import (
    CathieAgent, JimAgent, RayAgent, RedditAgent, WarrenAgent,
    build_all_personas,
)
from agents.synthesis import SynthesisAgent
from infra.config import get_settings
from infra.llm_client import LLMClient
from infra.news_cache import NewsCache
from infra.price_loader import PriceLoader
from infra.rag import RAGStore
from orchestrator.backtest import SMACrossover, run_backtest, run_multi_backtest
from orchestrator.replay import highlight_reel, replay_frames
from orchestrator.run_context import RunContext
from orchestrator.stress_test import Regime, run_stress_test
from sim.schemas import MultiBacktestResult
from ui.components.agent_detail import render_agent_detail
from ui.components.agent_strip import render_agent_strip
from ui.components.debate_theater import render_debate_theater
from ui.components.header import render_header
from ui.components.hero_chart import build_hero_figure, build_hero_figure_multi
from ui.components.leaderboard import render_leaderboard
from ui.components.replay_controls import render_replay_controls
from ui.components.stress_matrix import render_stress_matrix
from ui.components.synthesis_panel import render_synthesis_panel
from ui.components.tts_player import render_tts_player
from ui.components.whatif_panel import render_whatif_panel
from ui.theme import label_for


st.set_page_config(page_title="Stock Strategizer", layout="wide")

settings = get_settings()
inputs = render_header(settings)

_DEFAULT_STATE = {
    "last_result": None,
    "last_multi": None,
    "last_price_df": None,
    "last_run_id": None,
    "last_llm_totals": None,
    "last_strategy": None,
    "last_debate": None,
    "last_synthesis": None,
    "last_llm": None,
    "last_ctx": None,            # kept alive for what-if re-runs
    "debate_jump_date": None,
    # M7
    "last_stress": None,
    # M8
    "last_narration": None,
    "last_tts_audio": None,
    "replay_frame_idx": 0,
}

for k, v in _DEFAULT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _build_strategy(name: str, ctx: RunContext):
    """Returns (strategy_or_list, llm_or_none, rag_or_none, judge_or_none, is_multi)."""
    if name == "warren":
        llm = LLMClient(settings, logger=ctx.logger)
        rag = RAGStore(persist_dir=settings.paths.cache_dir / "chroma",
                       settings=settings, logger=ctx.logger)
        return (
            WarrenAgent(llm=llm, logger=ctx.logger, rag=rag),
            llm, rag, JudgeAgent(llm=llm, logger=ctx.logger), False,
        )
    if name == "all_personas":
        llm = LLMClient(settings, logger=ctx.logger)
        rag = RAGStore(persist_dir=settings.paths.cache_dir / "chroma",
                       settings=settings, logger=ctx.logger)
        return (
            build_all_personas(llm=llm, logger=ctx.logger, rag=rag),
            llm, rag, JudgeAgent(llm=llm, logger=ctx.logger), True,
        )
    return SMACrossover(), None, None, None, False


if inputs.run_clicked:
    if inputs.start >= inputs.end:
        st.error("Start date must be before end date.")
    elif inputs.strategy in ("warren", "all_personas") and not settings.openai_api_key:
        st.error("LLM strategies need an OpenAI key. Set OPENAI_API_KEY or fill in api.key.")
    else:
        progress_bar = st.progress(0.0, text="Starting...")
        progress_msg = st.empty()

        def progress_cb(stage: str, current: int, total: int, msg: str) -> None:
            pct = (current / total) if total > 0 else 0.0
            if stage == "decisions":
                pct = 0.05 + pct * 0.85
            elif stage == "init":
                pct = 0.02
            elif stage == "metrics":
                pct = 0.92
            elif stage == "judge":
                pct = 0.95
            progress_bar.progress(min(pct, 0.99), text=msg)
            progress_msg.caption(msg)

        ctx = RunContext.create(settings)
        try:
            strategy, llm, rag, judge, is_multi = _build_strategy(inputs.strategy, ctx)
            if is_multi:
                multi = run_multi_backtest(
                    ctx=ctx, ticker=inputs.ticker,
                    start=inputs.start.isoformat(),
                    end=inputs.end.isoformat(),
                    starting_capital=inputs.capital,
                    strategies=strategy, cadence=inputs.cadence,
                    progress=progress_cb, judge=judge,
                )
                st.session_state.last_multi = multi
                st.session_state.last_result = None
            else:
                result = run_backtest(
                    ctx=ctx, ticker=inputs.ticker,
                    start=inputs.start.isoformat(),
                    end=inputs.end.isoformat(),
                    starting_capital=inputs.capital,
                    strategy=strategy, cadence=inputs.cadence,
                    progress=progress_cb,
                )
                if judge is not None and hasattr(strategy, "persona"):
                    progress_cb("judge", 1, 1, "Judging adherence...")
                    try:
                        result.judge_score = judge.score(strategy.persona, result)
                    except Exception as e:
                        ctx.logger.event("judge_error", component="app",
                                         level="WARNING", agent=strategy.name,
                                         payload={"msg": str(e)})
                st.session_state.last_result = result
                st.session_state.last_multi = None

            loader = PriceLoader(settings.paths.prices_db, logger=ctx.logger)
            price_df = loader.load(inputs.ticker, inputs.start.isoformat(),
                                   inputs.end.isoformat())
            st.session_state.last_price_df = price_df
            st.session_state.last_run_id = ctx.run_id
            st.session_state.last_llm_totals = llm.totals() if llm else None
            st.session_state.last_strategy = inputs.strategy
            st.session_state.last_llm = llm
            st.session_state.last_ctx = ctx
            # Reset derivative state on new backtest.
            for key in ("last_debate", "last_synthesis", "debate_jump_date",
                        "last_stress", "last_narration", "last_tts_audio", "replay_frame_idx"):
                st.session_state[key] = _DEFAULT_STATE.get(key)
            progress_bar.progress(1.0, text="Done.")
        except Exception as e:
            ctx.logger.event(
                "error", component="app", level="ERROR",
                payload={"type": type(e).__name__, "msg": str(e)},
            )
            st.error(f"Backtest failed: {e}")
        finally:
            ctx.close()
            progress_bar.empty()
            progress_msg.empty()


multi = st.session_state.last_multi
result = st.session_state.last_result
price_df = st.session_state.last_price_df
llm_totals = st.session_state.last_llm_totals


def _news_status_banner(ticker: str) -> None:
    if inputs.strategy not in ("warren", "all_personas"):
        return
    news_path = settings.paths.cache_dir / "news.sqlite"
    if not news_path.exists():
        st.warning(
            f"No news cache yet — running in **price-only mode** for {ticker}. "
            f"Run `python -m scrapers.populate_demo_tickers --tickers {ticker}` to enrich."
        )
        return
    try:
        cache = NewsCache(news_path)
        s = cache.stats(ticker)
    except Exception:
        return
    if s["rows"] == 0:
        st.warning(
            f"News cache exists but has no rows for **{ticker}** — running in "
            f"**price-only mode** for this ticker. "
            f"Cached tickers: {', '.join(cache.tickers()) or '(none)'}."
        )
    else:
        chips = "  ·  ".join(f"{src}: {n}" for src, n in s["by_source"].items())
        st.success(
            f"News cache for **{ticker}**: {s['rows']} rows "
            f"({s['first_date']} → {s['last_date']})  ·  {chips}"
        )


# ===========================================================================
# Main rendering
# ===========================================================================

if multi is None and result is None:
    st.info("Pick a ticker and strategy and hit **Run backtest**.")

elif multi is not None:
    _news_status_banner(multi.ticker)
    render_agent_strip(multi)
    jump = st.session_state.get("debate_jump_date")
    fig = build_hero_figure_multi(multi, price_df, jump_date=jump)
    st.plotly_chart(fig, use_container_width=True)
    render_leaderboard(multi)

    st.markdown("#### Per-agent detail")
    tabs = st.tabs([label_for(r.agent) for r in multi.results])
    for tab, r in zip(tabs, multi.results):
        with tab:
            render_agent_detail(r, llm_totals=None)

    llm = st.session_state.last_llm
    ctx = st.session_state.last_ctx

    # -----------------------------------------------------------------------
    # M8: Replay + Highlight Reel
    # -----------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### Replay & Commentary")
    col_rep1, col_rep2, col_rep3, _ = st.columns([1, 1, 1, 3])
    with col_rep1:
        run_highlight = st.button("Highlight Reel", key="btn_highlight")
    with col_rep2:
        gen_narration = st.button(
            "Generate Narration",
            key="btn_narration",
            disabled=(llm is None or st.session_state.last_narration is not None),
        )
    with col_rep3:
        gen_tts = st.button(
            "Generate Audio",
            key="btn_tts",
            disabled=(
                st.session_state.last_narration is None
                or st.session_state.last_tts_audio is not None
            ),
        )

    if run_highlight:
        top_result = max(multi.results, key=lambda r: r.metrics.total_return)
        frames = highlight_reel(top_result, n=5)
        st.session_state.replay_frame_idx = 0
        st.session_state["highlight_frames"] = frames

    if gen_narration and llm is not None:
        top_result = max(multi.results, key=lambda r: r.metrics.total_return)
        with st.spinner("Broadcaster generating narration…"):
            try:
                broadcaster = BroadcasterAgent(llm=llm)
                script = broadcaster.narrate(top_result)
                st.session_state.last_narration = script
            except Exception as e:
                st.error(f"Narration failed: {e}")

    if gen_tts and st.session_state.last_narration is not None and llm is not None:
        with st.spinner("Generating audio (OpenAI TTS)…"):
            try:
                audio_bytes = llm.tts(st.session_state.last_narration.full_text())
                st.session_state.last_tts_audio = audio_bytes
            except Exception as e:
                st.error(f"TTS failed: {e}")

    # Show highlight frames.
    if "highlight_frames" in st.session_state and st.session_state["highlight_frames"]:
        render_replay_controls(
            frames=st.session_state["highlight_frames"],
            results=multi.results,
        )

    # Show TTS player.
    if st.session_state.last_tts_audio:
        render_tts_player(
            audio_bytes=st.session_state.last_tts_audio,
            script=st.session_state.last_narration,
        )
    elif st.session_state.last_narration:
        # Script ready, no audio yet — show text preview.
        with st.expander("Narration script preview", expanded=False):
            for seg in st.session_state.last_narration.segments:
                st.markdown(f"**{seg.sim_date}** — {seg.text}")

    # -----------------------------------------------------------------------
    # M6: Debate + Synthesis
    # -----------------------------------------------------------------------
    st.markdown("---")
    if llm is not None:
        col_btn_debate, col_btn_synth, _ = st.columns([1, 1, 4])
        with col_btn_debate:
            run_debate = st.button("Run Debate", key="btn_debate",
                                   disabled=(st.session_state.last_debate is not None))
        with col_btn_synth:
            run_synthesis = st.button(
                "Synthesise",
                key="btn_synth",
                disabled=(
                    st.session_state.last_debate is None
                    or st.session_state.last_synthesis is not None
                ),
            )

        if run_debate:
            from agents.base import PersonaConfig
            personas = [PersonaConfig.load(name)
                        for name in ("warren", "cathie", "ray", "jim", "reddit")]
            with st.spinner("Agents are debating…"):
                try:
                    orchestrator = DebateOrchestrator(
                        personas=personas,
                        results=multi.results,
                        llm=llm,
                        ticker=multi.ticker,
                    )
                    transcript = orchestrator.run()
                    st.session_state.last_debate = transcript
                except Exception as e:
                    st.error(f"Debate failed: {e}")

        if run_synthesis and st.session_state.last_debate is not None:
            with st.spinner("Chief Strategist is synthesising…"):
                try:
                    synth_agent = SynthesisAgent(llm=llm)
                    rec = synth_agent.synthesise(
                        results=multi.results,
                        transcript=st.session_state.last_debate,
                    )
                    st.session_state.last_synthesis = rec
                except Exception as e:
                    st.error(f"Synthesis failed: {e}")

        if st.session_state.last_debate is not None:
            if st.session_state.last_synthesis is not None:
                left_col, right_col = st.columns([3, 2])
                with left_col:
                    render_debate_theater(st.session_state.last_debate)
                with right_col:
                    render_synthesis_panel(st.session_state.last_synthesis)
            else:
                render_debate_theater(st.session_state.last_debate)

    # -----------------------------------------------------------------------
    # M7: Stress Test + What-If
    # -----------------------------------------------------------------------
    st.markdown("---")
    stress_tab, whatif_tab = st.tabs(["Stress Test", "What-If"])

    with stress_tab:
        if llm is not None and ctx is not None:
            run_stress_btn = st.button(
                "Run Stress Test",
                key="btn_stress",
                disabled=(st.session_state.last_stress is not None),
            )
            if run_stress_btn:
                stress_progress = st.empty()
                p_bar = st.progress(0.0)

                def stress_cb(stage, current, total, msg):
                    pct = (current / total) if total > 0 else 0.0
                    p_bar.progress(min(pct, 0.99), text=msg)
                    stress_progress.caption(msg)

                with st.spinner("Running stress test across regimes…"):
                    try:
                        from agents.personas import build_all_personas
                        from infra.rag import RAGStore
                        rag = RAGStore(
                            persist_dir=settings.paths.cache_dir / "chroma",
                            settings=settings,
                        )
                        stress_strategies = build_all_personas(llm=llm, rag=rag)
                        stress_result = run_stress_test(
                            ctx=ctx,
                            ticker=multi.ticker,
                            strategies=stress_strategies,
                            progress=stress_cb,
                        )
                        st.session_state.last_stress = stress_result
                        p_bar.empty()
                        stress_progress.empty()
                    except Exception as e:
                        st.error(f"Stress test failed: {e}")

            if st.session_state.last_stress is not None:
                render_stress_matrix(st.session_state.last_stress)
        else:
            st.info("Stress test requires an LLM strategy (all_personas).")

    with whatif_tab:
        if llm is not None and ctx is not None:
            render_whatif_panel(multi, llm, ctx)
        else:
            st.info("What-if requires an LLM strategy (all_personas).")

else:
    # Single-agent result
    _news_status_banner(result.ticker)
    m = result.metrics
    bh = result.buy_and_hold_metrics
    cols = st.columns(6)
    cols[0].metric(
        "Total Return", f"{m.total_return*100:,.2f}%",
        delta=f"{(m.total_return - bh.total_return)*100:+,.2f}% vs B&H" if bh else None,
    )
    cols[1].metric("CAGR", f"{m.cagr*100:,.2f}%")
    cols[2].metric("Sharpe", f"{m.sharpe:.2f}")
    cols[3].metric("Max Drawdown", f"{m.max_drawdown*100:,.2f}%")
    cols[4].metric("Volatility", f"{m.volatility*100:,.2f}%")
    cols[5].metric("Trades", f"{m.num_trades}")

    jump = st.session_state.get("debate_jump_date")
    fig = build_hero_figure(result, price_df, jump_date=jump)
    st.plotly_chart(fig, use_container_width=True)
    render_agent_detail(result, llm_totals=llm_totals)

    # M8: Replay for single agent.
    st.markdown("---")
    llm = st.session_state.last_llm
    col_hl, col_nar, col_tts, _ = st.columns([1, 1, 1, 3])
    with col_hl:
        if st.button("Highlight Reel", key="btn_single_highlight"):
            frames = highlight_reel(result, n=5)
            st.session_state["highlight_frames"] = frames
    with col_nar:
        if st.button("Generate Narration", key="btn_single_nar",
                     disabled=(llm is None or st.session_state.last_narration is not None)):
            with st.spinner("Generating narration…"):
                try:
                    broadcaster = BroadcasterAgent(llm=llm)
                    script = broadcaster.narrate(result)
                    st.session_state.last_narration = script
                except Exception as e:
                    st.error(f"Narration failed: {e}")
    with col_tts:
        if st.button("Generate Audio", key="btn_single_tts",
                     disabled=(st.session_state.last_narration is None
                                or st.session_state.last_tts_audio is not None)):
            with st.spinner("Generating audio…"):
                try:
                    audio_bytes = llm.tts(st.session_state.last_narration.full_text())
                    st.session_state.last_tts_audio = audio_bytes
                except Exception as e:
                    st.error(f"TTS failed: {e}")

    if "highlight_frames" in st.session_state and st.session_state["highlight_frames"]:
        render_replay_controls(
            frames=st.session_state["highlight_frames"],
            results=[result],
        )
    if st.session_state.last_tts_audio:
        render_tts_player(
            audio_bytes=st.session_state.last_tts_audio,
            script=st.session_state.last_narration,
        )
    elif st.session_state.last_narration:
        with st.expander("Narration script", expanded=False):
            for seg in st.session_state.last_narration.segments:
                st.markdown(f"**{seg.sim_date}** — {seg.text}")

    with st.expander(f"Trade log ({len(result.trades)} trades)", expanded=False):
        if result.trades:
            rows = [
                {
                    "decision": t.decision_date.isoformat(),
                    "fill": t.fill_date.isoformat(),
                    "side": t.side.value,
                    "qty": round(t.qty, 4),
                    "price": round(t.price, 2),
                    "value": round(t.value, 2),
                }
                for t in result.trades
            ]
            st.dataframe(rows, use_container_width=True)
        else:
            st.write("No trades executed.")


footer_bits = []
if st.session_state.last_run_id:
    footer_bits.append(f"Run ID: `{st.session_state.last_run_id}`")
if llm_totals:
    footer_bits.append(
        f"LLM: {llm_totals['calls']} calls "
        f"({llm_totals['hits']} cached) · ${llm_totals['cost_usd']:.4f}"
    )
if st.session_state.last_run_id:
    footer_bits.append(
        f"Logs: `{settings.paths.runs_dir}/{st.session_state.last_run_id}/events.jsonl`"
    )
if footer_bits:
    st.caption("  ·  ".join(footer_bits))
