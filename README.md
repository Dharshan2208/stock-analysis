# Multi Agent Stock Research System

An explainable multi agent system for stock research.
Type a ticker (`AAPL`) or natural language (`Analyze Microsoft`) and get a **traceable investment recommendation** with sentiment, confidence, risk, rationale, key signals, and conflicts.

Built with **LangGraph + Gemini + yfinance + Serper**, orchestrated as:

> **4 parallel analyst agents → debate → synthesis → validated recommendation**

---

## System Architecture

![Multi-Agent Stock Research System Architecture](docs/architecture.png)

- **Editable source**: [`docs/architecture.excalidraw`](docs/architecture.excalidraw) — open in [excalidraw.com](https://excalidraw.com) (`Menu → Open`) to view, edit, or re-export.
- **State contract**: All state flows through a single validated model: `ResearchState` (`models/state.py`).

| Phase | What happens | Failure mode |
| ----- | ------------ | ------------ |
| `prepare` | Sets `phase=collecting_analyses` and `max_debate_rounds=settings.max_debate_rounds` (default `3`) | `ResearchState` validator uppercases `symbol` |
| Parallel analysts | Each returns `AgentAnalysis{agent_name, symbol, agent_confidence, summary, signals, reasoning, tool_calls, metadata}` | `_run_agent_node` fallback with `agent_confidence=0.0` and `metadata["error"]` — one failure never blocks others |
| `begin_debate` + `debate_round` | `DebateModerator.run_round()` checks rule-based conflicts first (LLM JSON critique fallback) → `DebateRound{round_number, contributions}` | Error round with `debate_moderator` message, continues |
| `synthesize` | `PortfolioSynthesizer.synthesize()` computes deterministic sentiment/confidence/risk/conflicts + LLM rationale (deterministic fallback) → `Recommendation` | Conservative `neutral / 0.0 / high` fallback |
| `finalize` | Sets `phase=complete`, CLI formats errors & recommendation with `colorama` | Errors printed separately |

---

## Agents (each has computational purpose — no roleplay)

| Agent | File | Inputs → Outputs | Signals example |
| ----- | ---- | ---------------- | --------------- |
| **Market Data Analyst** | `agents/market_data_analyst.py` | OHLCV (intraday → daily fallback) via `MarketDataProvider` → price action summary | `price_vs_day_range`, `volume_spike` |
| **Fundamentals Analyst** | `agents/fundamentals_analyst.py` | Valuation / profitability / growth / health via `FundamentalsProvider` (yfinance) | `pe_vs_sector`, `roe_strength`, `debt_risk` |
| **Technical Analyst** | `agents/technical_analyst.py` | 6mo daily OHLCV (60 bars via `YFinanceMarketData`) → SMA 5/10/20, RSI-14, MACD (12/26/9), volatility | `sma_trend`, `rsi_overbought`, `macd_cross` |
| **News Intelligence** | `agents/news_intelligence_agent.py` | `SerperNewsProvider` (`Serper.dev` + `newspaper3k` full-text) → regex event/sentiment signals + shared Gemini summary | `earnings_news`, `regulatory_risk`, `positive_sentiment` |
| **Debate Moderator** | `agents/debate_moderator.py` | All 4 `AgentAnalysis` → rule-based conflicts (LLM JSON critique fallback), up to `max_debate_rounds=3` | Conflict surfacing, not new signals |
| **Portfolio Synthesizer** | `agents/portfolio_synthesizer.py` | Analyses + debate → deterministic scoring + LLM rationale → `Recommendation{sentiment, confidence, rationale, risk_level, estimated_timeframe, key_signals, conflicting_signals}` | Final weighing |

Shared LLM: `ChatGoogleGenerativeAI(model=settings.gemini_model, temperature=0.23)` (defaults to `gemini-3.5-flash` in `config/settings.py`) — built once in `main.py`, injected into every agent for consistency + cost control.

---

## State & Explainability

`models/state.py`:

- `Signal{name, value, direction: bullish|bearish|neutral}`
- `ToolCallRecord{tool_name, input, output_summary, success, error}` — full audit trail
- `AgentAnalysis{agent_name, symbol, agent_confidence, summary, signals, reasoning, tool_calls}`
- `DebateContribution{agent_name, message, challenge_to, supporting_evidence}` + `DebateRound`
- `Recommendation{symbol, sentiment, confidence, rationale, risk_level, estimated_timeframe, key_signals, conflicting_signals}`
- `ResearchState{user_query, symbol, analyses, debate_rounds, recommendation, errors, agent_execution_order, phase, current_round}`

Every recommendation must explain: **supporting signals, conflicting evidence, uncertainty, assumptions, confidence**. Opaque outputs are rejected by design — see `prompts/` and `PortfolioSynthesizer`.

---

## Project Structure

```
main.py                  # CLI + extract_symbol + formatted output
config/settings.py       # env, model names, max_debate_rounds, timeframe
graphs/research_graph.py # LangGraph orchestration (prepare → parallel → debate → synthesize)
agents/                  # 4 analysts + debate_moderator + portfolio_synthesizer + base + registry
models/state.py          # Pydantic state (single source of truth)
services/                # MarketDataProvider, FundamentalsProvider (yfinance), NewsProvider (serper)
tools/                   # price_ohlcv, fundamentals, stock_news/new_summariser, trend_analysis
prompts/                 # agent system prompts
docs/architecture.excalidraw  # editable architecture diagram (Excalidraw)
docs/architecture.png          # rendered architecture diagram (embedded above)
output/                  # example screenshots (AAPL.png, TSLA.png)
tests/                   # graph + agent resilience tests
```

---

## Setup and Installation

### Prerequisites

- Python 3.9+ (repo targets `>=3.14` in `pyproject.toml` — use 3.11+ if needed)
- `uv` package manager
- API keys for:
  - Google Generative AI (`ChatGoogleGenerativeAI` + shared Gemini)
  - Serper.dev (`stock_news` in `tools/news.py`)
  - Groq (`summarize_with_groq` in `tools/news.py` — `llama-3.3-70b-versatile`)

### Environment Variables

Create `.env` in root (see `.env.example`):

```
GOOGLE_API_KEY=your_google_generative_ai_api_key
SERPER_API_KEY=your_serper_dev_api_key
GROQ_API_KEY=your_groq_api_key
```

### Installation

```bash
git clone https://github.com/Dharshan2208/stock-analysis.git
cd stock-analysis-chatbot

pip install uv
uv sync
```

### Running the Chatbot

```bash
uv run main.py
```

Interact in terminal:

```
You: AAPL
Researching AAPL...
================ INVESTMENT RECOMMENDATION ================
...
You: Analyze MSFT
You: What about Google (GOOGL)?
You: exit
```

Ticker extraction (`main.py:extract_symbol`): direct `AAPL` → bracketed `Apple (AAPL)` → `Analyze X` → uppercase token.

---

## Tool Details

### `tools/market.py` — `price_ohlcv(symbol)`

Yahoo Finance, prioritizes 1-min intraday (last 10 candles), falls back to daily.

### `tools/fundamentals.py` — `fundamentals(symbol)`

Sector/industry, P/E, market cap, margins, ROE, revenue growth, debt/cash, etc.

### `tools/news.py` — `stock_news` + `new_summariser(symbol)`

Serper.dev Google News → `newspaper3k` full-text → Groq `llama-3.3-70b-versatile` → price-moving events, numbers, sentiment, risks/catalysts.

### `tools/trend.py` — `trend_analysis(symbol, period=7d|30d)`

30-min (30d) or 1-h (7d) OHLCV → EMA, MACD, RSI, Bollinger, volume → verdict + confidence + signals.

---

## Example Outputs

<p align="center">
  <img src="output/AAPL.png" alt="AAPL" width="800" />
  <br />
  <img src="output/TSLA.png" alt="TSLA" width="800" />
</p>

---

## Editing the Diagram

1. Go to [excalidraw.com](https://excalidraw.com)
2. `Menu → Open` → select `docs/architecture.excalidraw`
3. Edit, then save back to `docs/architecture.excalidraw` and re-export `docs/architecture.png` (2× scale) so the embedded README diagram stays in sync.

Color legend (matches Excalidraw): teal = entry, cyan = CLI, blue = graph nodes, amber = debate loop, green = output / yfinance, coral = external API / LLM, dashed = conditional loop.

---

## Contribution

Fork, open issues, or submit PRs. Keep agents purposeful, outputs evidence linked, and update `docs/architecture.excalidraw` when the graph changes.

## Note

Personal learning project — will improve regularly.