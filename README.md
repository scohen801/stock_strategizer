# Stock Strategizer

A multi-agent AI stock strategy advisor built with Python, Streamlit, and the OpenAI API. Five persona-agents — each modeled on a distinct investment philosophy — independently backtest strategies on any ticker, then debate each other in three rounds, get scored by an LLM judge on philosophy adherence, and produce a synthesized Chief Strategist recommendation.

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Streamlit](https://img.shields.io/badge/streamlit-1.32%2B-red) ![OpenAI](https://img.shields.io/badge/openai-gpt--4o--mini-green) ![Tests](https://img.shields.io/badge/tests-102%20passing-brightgreen)

---

## What it does

Run a backtest on any ticker and watch five distinct AI investors race each other:

| Persona | Philosophy | Key rule |
| --- | --- | --- |
| **Warren** (Value) | Buy great businesses at fair prices; ignore short-term noise | No sells within 30 days of a buy |
| **Cathie** (Growth) | Invest in disruptive innovation; high conviction, concentrated positions | Minimum buy size 40% of cash |
| **Ray** (Risk-balanced) | All-weather portfolio; explicit position limits; never over-concentrate | Max position fraction 50% |
| **Jim** (Technicals) | Price action and momentum tell the whole story | No pure fundamentals-only trades |
| **Reddit** (Sentiment) | Crowd momentum and viral catalysts; move fast | Cooldown period after a losing trade |

Each agent:

1. Receives a `MarketView` scoped to the current simulation date (no future data)
2. Queries its own ChromaDB RAG collection of real investment writings
3. Reads relevant news headlines from the SQLite news cache
4. Makes a structured `BUY / SELL / HOLD` decision via the OpenAI API
5. Has its decision validated against hard rules; violations trigger a re-prompt loop (max 2 retries), then force `HOLD`

After the backtest, you can:

- **Debate**: watch agents argue in 3 rounds (critique → rebuttal → closing), with citation chips that jump the chart to the referenced date
- **Synthesise**: get a Chief Strategist recommendation distilling all five views
- **Stress test**: re-run all agents across historical regimes (2008 GFC, 2020 COVID crash, 2022 selloff, 2017 bull run, 2021 bull)
- **What-if**: mutate a single rule parameter for any agent and overlay the equity curves
- **Replay**: step through the highlight reel of the five most dramatic moments
- **Narrate**: generate a broadcaster-style narration script and play it back as audio (OpenAI TTS)

---

## Screenshots

> Run `streamlit run app.py`, pick a ticker, hit **Run backtest**.

The UI has five layers:

- **Agent strip** — persona cards with sparklines and adherence scores
- **Hero chart** — price overlaid with color-coded trade markers + equity curves (drawdown periods shaded red)
- **Leaderboard** — all five agents ranked with Sharpe, max DD, win rate
- **Debate theater** — chat-style transcript with clickable citation chips
- **Synthesis panel** — entry, exit, watch-for signals, and caveats

---

## Setup

### Requirements

- Python 3.10+
- An OpenAI API key (required for LLM strategies; M1 SMA crossover needs no key)

### Install

```bash
git clone https://github.com/your-username/stock-strategizer.git
cd stock-strategizer

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### API key

Either set the environment variable:

```bash
export OPENAI_API_KEY="sk-..."
```

Or create an `api.key` file in the repo root:

```text
OPENAI_API_KEY = "sk-..."
```

### Run

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

---

## Project structure

```text
stock_strategizer/
├── app.py                        # Streamlit entry point
├── config/
│   ├── settings.yaml             # paths, capital, cadence, execution
│   ├── models.yaml               # role → model mapping (flip gpt-4o-mini → gpt-4o per role)
│   ├── regimes.yaml              # historical stress-test windows
│   └── personas/                 # one YAML per agent: system prompt + hard rules
│       ├── warren.yaml
│       ├── cathie.yaml
│       ├── ray.yaml
│       ├── jim.yaml
│       └── reddit.yaml
├── agents/
│   ├── base.py                   # LLMAgent: prompt builder, LLM call, rule enforcement loop
│   ├── personas.py               # WarrenAgent, CathieAgent, RayAgent, JimAgent, RedditAgent
│   ├── judge.py                  # JudgeAgent: philosophy adherence scorer (0-100)
│   ├── debate.py                 # DebateOrchestrator: 3-round structured debate
│   ├── synthesis.py              # SynthesisAgent: Chief Strategist recommendation
│   └── broadcaster.py            # BroadcasterAgent: narration script for TTS
├── sim/
│   ├── market_view.py            # Point-in-time data abstraction (no future leakage)
│   ├── portfolio.py              # Cash, shares, FIFO PnL, holding days
│   ├── executor.py               # Apply Decision → next-bar fill
│   ├── rule_enforcer.py          # Validate decisions against persona rules
│   ├── metrics.py                # Sharpe, max drawdown, CAGR, win rate
│   └── schemas.py                # All Pydantic models (wire format across layers)
├── orchestrator/
│   ├── backtest.py               # run_backtest + run_multi_backtest (parallel)
│   ├── stress_test.py            # N agents × M regimes (isolated, parallel)
│   ├── replay.py                 # Frame-by-frame replay + highlight reel
│   └── run_context.py            # run_id, logger handle, per-run paths
├── infra/
│   ├── config.py                 # pydantic-settings loader
│   ├── llm_client.py             # OpenAI wrapper: structured outputs + cache + TTS
│   ├── price_loader.py           # yfinance + SQLite OHLCV cache
│   ├── news_cache.py             # SQLite news store: schema + read/write
│   ├── rag.py                    # ChromaDB wrapper: per-persona collections
│   └── logger.py                 # Structured JSONL run logger
├── scrapers/
│   ├── scrape_yfinance_news.py   # yfinance news headlines
│   ├── scrape_sec_edgar.py       # SEC EDGAR 8-K / 10-Q / 10-K filings
│   ├── scrape_gdelt.py           # GDELT news (best-effort)
│   ├── scrape_wikipedia.py       # Wikipedia company articles
│   └── populate_demo_tickers.py  # Orchestrates all four scrapers for ~20 tickers
├── ui/
│   ├── theme.py                  # Persona colors + label map
│   └── components/
│       ├── header.py
│       ├── hero_chart.py         # Price + equity curves + drawdown shading
│       ├── agent_strip.py        # 5 persona cards with sparklines
│       ├── agent_detail.py       # Expandable per-agent decisions + rule violations
│       ├── leaderboard.py        # Ranked table with all metrics
│       ├── debate_theater.py     # Chat-style debate with citation chips
│       ├── synthesis_panel.py    # Chief Strategist recommendation card
│       ├── stress_matrix.py      # Robustness heatmap (agents × regimes)
│       ├── whatif_panel.py       # Mutated-rule overlay chart
│       ├── replay_controls.py    # Step-through highlight reel
│       └── tts_player.py         # Browser audio player + transcript
├── data/
│   ├── cache/                    # prices.sqlite, llm.sqlite, news.sqlite, chroma/
│   ├── corpora/                  # RAG source texts (one folder per persona)
│   │   ├── warren/  cathie/  ray/  jim/  reddit/
│   └── runs/                     # Per-run JSONL event logs
├── scripts/
│   └── ingest_corpora.py         # One-time: embed persona corpora into ChromaDB
└── tests/                        # 102 tests across all layers
```

---

## Configuration

### Switching models

Open `config/models.yaml` and flip any role to `gpt-4o` — no code changes needed:

```yaml
roles:
  persona:     gpt-4o        # upgrade all five agents
  judge:       gpt-4o-mini   # keep judge cheap
  debate:      gpt-4o-mini
  synthesis:   gpt-4o
  broadcaster: gpt-4o-mini
  tts:         tts-1
```

### Decision cadence

In `config/settings.yaml` set `cadence: daily` or `cadence: weekly`. Weekly (every Monday) is the default; daily generates ~5× more LLM calls over a 2-year window.

### Dry-run mode (demo-safe)

Set `dry_run: true` in `config/settings.yaml`. With dry-run on, any LLM call that isn't already in `data/cache/llm.sqlite` raises instead of hitting the API. Pre-warm the cache with one live run, then flip to dry-run for the demo — zero API cost, fully deterministic.

---

## Populating the news cache

News enriches the agents' decision context with real headlines. Without it, agents reason from price data and their RAG corpus only.

```bash
# Populate ~20 demo tickers (AAPL, MSFT, NVDA, TSLA, GOOG, META, AMZN, ...)
python -m scrapers.populate_demo_tickers

# Single ticker
python -m scrapers.populate_demo_tickers --tickers AAPL NVDA

# Individual scrapers
python -m scrapers.scrape_yfinance_news --tickers AAPL
python -m scrapers.scrape_sec_edgar --tickers AAPL
python -m scrapers.scrape_gdelt --tickers AAPL
python -m scrapers.scrape_wikipedia --tickers AAPL
```

All scrapers are idempotent — re-running only inserts missing rows.

---

## RAG corpus ingestion

Each persona has a ChromaDB collection seeded from text files in `data/corpora/<persona>/`. To ingest:

```bash
python scripts/ingest_corpora.py
```

The corpus files are plain `.txt` files. Edit them to add more source material (annual letters, interviews, transcripts). The collection is rebuilt if you re-run ingest.

---

## Determinism and caching

All LLM responses are cached in `data/cache/llm.sqlite`, keyed by a SHA-256 hash of `(model, system_prompt, user_message, schema_json, temperature, seed)`. Running the exact same backtest twice produces byte-identical results after the first run — zero API cost on the second run.

The `data/cache/` directory can be committed to a USB stick or shared drive before a demo to guarantee offline + zero-cost presentation.

---

## Inspecting run logs

Every run writes a structured JSONL log to `data/runs/<run_id>/events.jsonl`. Each line:

```json
{"ts": "2024-01-15T10:23:45Z", "run_id": "...", "level": "INFO",
 "component": "agent", "event": "agent_decision_returned",
 "agent": "warren", "sim_date": "2023-06-05",
 "payload": {"action": "BUY", "size": 0.8, "conviction": 0.9, ...}}
```

Stream it live while a backtest runs:

```bash
tail -f data/runs/<run_id>/events.jsonl | python -m json.tool
```

---

## Running tests

```bash
pytest tests/                  # all 102 tests
pytest tests/ -k leakage       # future-leakage guard only
pytest tests/ -k cache         # LLM cache determinism
pytest tests/ -v --tb=short    # verbose with short tracebacks
```

Tests never call the OpenAI API. LLM calls are monkeypatched at the `_call_api` level, and the news cache / price loader use `tmp_path` fixtures.

---

## Hard-rule enforcement

Each persona's `config/personas/<name>.yaml` defines binding constraints enforced in Python after every LLM decision. A violation triggers:

1. A re-prompt with the violation explained in plain English (up to 2 retries)
2. A forced `HOLD` if the agent still violates after all retries
3. A `rule_violation` log event and a counter on the agent card

Example violation message sent back to the LLM:

> *"You attempted to SELL after holding for only 18 day(s). Your minimum holding period is 30 days. You must HOLD instead."*

Available rules per persona:

| Rule | Type | Description |
| --- | --- | --- |
| `min_holding_days` | int | Minimum days between a BUY and the next SELL |
| `max_position_fraction` | float | Maximum fraction of equity in a single BUY |
| `min_buy_size` | float | Minimum BUY size fraction (prevents nibbling) |
| `cooldown_after_loss_days` | int | No BUY for N days after a losing close |
| `forbid_action` | list[str] | Flat-out forbidden actions (e.g. `["SELL"]`) |

---

## Stress test regimes

Five preset historical windows are defined in `config/regimes.yaml`:

| Name | Window | Regime |
| --- | --- | --- |
| `gfc_crash` | 2008-01-02 → 2009-03-31 | Global Financial Crisis |
| `covid_crash` | 2020-01-02 → 2020-12-31 | COVID crash + V-shape recovery |
| `selloff_2022` | 2022-01-03 → 2022-12-30 | Rate-hike bear market |
| `bull_2017` | 2017-01-03 → 2017-12-29 | Low-vol momentum bull |
| `post_covid_bull` | 2021-01-04 → 2021-12-31 | Stimulus-driven bull |

Add custom regimes by appending to `regimes.yaml` — no code changes needed.

---

## Architecture invariants

Two properties are enforced throughout and tested explicitly:

**1. No future data leakage**
Every agent receives a `MarketView(as_of=sim_date)`. All accessors — `.prices()`, `.sma()`, `.news()`, `.recent_news()` — clamp their results to `timestamp <= as_of`. It is impossible for an agent to see tomorrow's price or a news headline from the future. This is verified by 7 dedicated leakage tests in `tests/test_market_view.py` and `tests/test_market_view_news.py`.

**2. Deterministic replays**
The only randomness in the system is the LLM. `LLMClient` caches every response keyed by a hash of all inputs including the schema JSON. The same backtest run twice produces byte-identical results on the second run (all 14+ LLM calls served from cache). Tested in `tests/test_llm_cache.py`.

---

## Cost estimates

Using `gpt-4o-mini` defaults on a 2-year weekly backtest of one ticker:

| Operation | Approx. calls | Approx. cost |
| --- | --- | --- |
| Single agent (Warren) | ~104 | ~$0.003 |
| All 5 agents in parallel | ~520 | ~$0.015 |
| Debate (3 rounds, 5 agents) | ~15 | ~$0.001 |
| Judge (5 agents) | 5 | <$0.001 |
| Synthesis | 1 | <$0.001 |
| Broadcaster narration | 1 | <$0.001 |
| **Total (all features, cold cache)** | **~542** | **~$0.02** |

All costs drop to $0 on subsequent identical runs due to SQLite caching.

---

## License

MIT
