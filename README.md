# Multi Agent Stock Research System

An explainable multi agent system for stock research.
Type a ticker (`AAPL`) or natural language (`Analyze Microsoft`) and get a **traceable investment recommendation** with sentiment, confidence, risk, rationale, key signals, and conflicts.

Built with **LangGraph + Gemini + yfinance + Serper + Groq**, orchestrated as:

> **4 parallel analyst agents → debate → synthesis → validated recommendation**

---

## System Architecture

### Excalidraw diagram (source of truth)

The full architecture diagram is versioned in this repo:

- **`docs/architecture.excalidraw`** — open in [excalidraw.com](https://excalidraw.com) → `Open` → load the file to view / edit / export PNG / SVG.

### Mermaid Diagram

```mermaid
flowchart TB
    User(["User Query<br/>AAPL / Analyze MSFT"]) --> CLI["CLI Entry (main.py)<br/>extract_symbol"]
    CLI --> PREP["prepare<br/>init ResearchState"]

    PREP --> MKT["Market Data Analyst<br/>OHLCV via yfinance"]
    PREP --> FUND["Fundamentals Analyst<br/>P/E, margins, health"]
    PREP --> TECH["Technical Analyst<br/>EMA, MACD, RSI, BB"]
    PREP --> NEWS["News Intelligence<br/>Serper + newspaper3k + Groq llama-3.3"]

    MKT --> DEBATE{"Debate Moderator<br/>challenge loop"}
    FUND --> DEBATE
    TECH --> DEBATE
    NEWS --> DEBATE

    DEBATE -- "max 3 rounds / until no challenge" --> SYNTH["Portfolio Synthesizer"]
    SYNTH --> OUT(["Recommendation<br/>sentiment + confidence + risk"])

    subgraph DATA["Data & LLM Layer"]
        YF["yfinance"]
        SERPER["Serper.dev + newspaper3k"]
        GROQ["Groq llama-3.3-70b-versatile"]
        GEMINI["Gemini(temp 0.23)<br/>shared by all agents"]
    end

    MKT -.-> YF
    FUND -.-> YF
    TECH -.-> YF
    NEWS -.-> SERPER
    NEWS -.-> GROQ
    MKT -.-> GEMINI
    FUND -.-> GEMINI
    TECH -.-> GEMINI
    NEWS -.-> GEMINI
    DEBATE -.-> GEMINI
    SYNTH -.-> GEMINI
```

### Execution flow

```
START
  → prepare                    # phase=collecting_analyses, init ResearchState
    → market_data_analyst      # parallel
    → fundamentals_analyst     # parallel
    → technical_analyst        # parallel
    → news_intelligence_agent  # parallel
  → begin_debate               # phase=debating, current_round=0
  → debate_round               # DebateModerator.run_round()
  → { debate_round ↔ synthesize }  # conditional: challenge_to != None and rounds < max
  → synthesize                 # PortfolioSynthesizer.synthesize() → Recommendation
  → finalize                   # phase=complete
→ END
```

All state flows through a single validated model: `ResearchState` (`models/state.py`).

| Phase | What happens | Failure mode |
| ----- | ------------ | ------------ |
| `prepare` | Builds `ResearchState(symbol, query, timeframe)` | Validates symbol uppercase |
| Parallel analysts | Each returns `AgentAnalysis{summary, signals, confidence, reasoning, tool_calls}` | Per-agent fallback `AgentAnalysis(confidence=0, error)` — one failure never blocks others |
| `begin_debate` + `debate_round` | `DebateModerator` produces `DebateRound{contributions, challenge_to}` | Error round with `debate_moderator` message, continues |
| `synthesize` | `PortfolioSynthesizer` weighs signals + conflicts → `Recommendation` | Conservative `neutral / 0.0 / high-risk` fallback |
| `finalize` | `phase=complete`, CLI formats with color | Errors printed separately |

---

## Agents (each has computational purpose — no roleplay)

| Agent | File | Inputs → Outputs | Signals example |
| ----- | ---- | ---------------- | --------------- |
| **Market Data Analyst** | `agents/market_data_analyst.py` | OHLCV (intraday → daily fallback) via `MarketDataProvider` → price action summary | `price_vs_day_range`, `volume_spike` |
| **Fundamentals Analyst** | `agents/fundamentals_analyst.py` | Valuation / profitability / growth / health via `FundamentalsProvider` (yfinance) | `pe_vs_sector`, `roe_strength`, `debt_risk` |
| **Technical Analyst** | `agents/technical_analyst.py` | 7d/30d hourly OHLCV → EMA crossover, MACD, RSI, Bollinger, volume | `ema_bullish_cross`, `rsi_overbought`, `bb_squeeze` |
| **News Intelligence** | `agents/news_intelligence_agent.py` | `Serper.dev` → `newspaper3k` full-text → `Groq llama-3.3-70b` summary → sentiment / catalysts / risks | `earnings_catalyst`, `regulatory_risk` |
| **Debate Moderator** | `agents/debate_moderator.py` | All 4 `AgentAnalysis` → challenges (`challenge_to`) + defenses, up to `max_debate_rounds=3` | Conflict surfacing, not new signals |
| **Portfolio Synthesizer** | `agents/portfolio_synthesizer.py` | Analyses + debate → `Recommendation{sentiment, confidence, rationale, risk_level, timeframe, key_signals, conflicting_signals}` | Final weighing |

Shared LLM: `ChatGoogleGenerativeAI(model=gemini-2.5-pro, temperature=0.23)` — built once in `main.py`, injected into every agent for consistency + cost control.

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
3. Edit, then `Save` back to the same file + export PNG/SVG into `docs/` if you want an inline image:
   `docs/architecture.png` → reference as `![Architecture](docs/architecture.png)` in README.

Color legend (matches Excalidraw): blue = user/io, light-blue = CLI, yellow = prepare/state, green = 4 parallel analysts, orange diamond = debate decision, purple = synthesis.

---

## Contribution

Fork, open issues, or submit PRs. Keep agents purposeful, outputs evidence linked, and update `docs/architecture.excalidraw` when the graph changes.

## Note

Personal learning project — will improve regularly.