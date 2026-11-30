# Portfolio Lens - Architecture and Codebase Guide

> Single reference for how this repository is built, how a request travels through it, where every number
> comes from and which safeguards stand between a large language model and the investor.
> Everything below was traced from the source code. Where something could not be confirmed from the code, it is
> marked **Not identified in the current implementation**.

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Technology stack](#2-technology-stack)
3. [Project directory structure](#3-project-directory-structure)
4. [High-level system architecture](#4-high-level-system-architecture)
5. [Component-level architecture](#5-component-level-architecture)
6. [Application workflow](#6-application-workflow)
7. [End-to-end data flows](#7-end-to-end-data-flows)
8. [Pipeline architecture](#8-pipeline-architecture)
9. [APIs and external integrations](#9-apis-and-external-integrations)
10. [Data storage architecture](#10-data-storage-architecture)
11. [Configuration and environment](#11-configuration-and-environment)
12. [Execution and deployment](#12-execution-and-deployment)
13. [Error handling, logging and monitoring](#13-error-handling-logging-and-monitoring)
14. [Security architecture](#14-security-architecture)
15. [Design decisions and patterns](#15-design-decisions-and-patterns)
16. [Codebase execution map](#16-codebase-execution-map)
17. [Dependencies and coupling](#17-dependencies-and-coupling)
18. [Limitations and improvements](#18-limitations-and-improvements)

---

## 1. Project overview

**Portfolio Lens** is a single-user web dashboard that helps a retail investor who is not a finance professional
understand their Indian (NSE) stock portfolio and decide what to do with each holding.

**The problem.** Retail investors get advice from noisy sources, and general-purpose chatbots state numbers
fluently whether or not they are true. Portfolio Lens gives a Buy / Hold / Sell view on each stock in which
**every number is traceable to a real data source**, and **no single model, least of all an LLM, can issue a
recommendation on its own.**

**What it does (verified in code):**

| Capability | Where it lives |
|---|---|
| Reads holdings from Zerodha Kite (live), Angel One (live) or a simulated Zerodha account | `broker/` |
| Converts news, NSE filings, XBRL financial results, price action and analyst views into numbered evidence sentences | `analysis/evidence.py` |
| Scores every evidence sentence with FinBERT and fuses the five sources with fixed weights | `analysis/sentiment.py` |
| Rule-based five-pillar scorecard (0-100) giving BUY / HOLD / SELL with plain-English reasons ("key 1") | `analysis/recommendation.py` |
| LLM "AI analyst" second opinion ("key 2"), every point citing evidence IDs, numbers fact-checked | `analysis/ai_analyst.py`, `analysis/grounding.py` |
| Final decision: BUY/SELL only when both keys agree, otherwise HOLD | `analysis/ai_analyst.combine` |
| Peer discovery for **any** NSE stock (NSE industry + Yahoo industry + LLM with live web search + curated list), validated against NSE's listing file | `analysis/peer_discovery.py`, `analysis/peer_pipeline.py` |
| Stocks, debt ETFs and tax-free bonds on one risk-return map and a 3 x 3 grid with computed reasons | `analysis/peer_analysis.py` |
| Screener over NIFTY 500 / Total Market / Microcap, with plain-English-to-filter translation by an LLM | `analysis/screener.py`, `analysis/screener_table.py` |
| Six portfolio strategies compared with an out-of-sample (no-hindsight) test, recommended per risk profile | `analysis/strategies.py` |
| Tax-free bond engine: identification, ex-interest-date detection and yield-to-maturity from NSE data only | `data/bonds.py`, `data/nse_archive.py` |
| Grounded chat assistant ("Lens") whose every answer is numerically fact-checked | `chatbot.py`, `server/api.py:/api/chat` |
| Independent end-to-end verifier that re-derives the app's outputs from NSE's own files | `scripts/live_check.py` |

**Intended users.** A single individual investor running the app locally (the server keeps per-process,
single-user state, see [Section 15](#15-design-decisions-and-patterns)). The repository also contains the
B.Tech thesis and presentation that describe the system (`thesis/`), which are build artefacts, not runtime code.

**In simple terms:** the app collects facts about each stock from official sources, turns them into short
sentences, lets a finance language model judge whether each sentence is good or bad news, combines that with
simple, visible rules, asks an AI for a second opinion that must quote its sources, checks every number the AI
writes, and only shows a BUY or SELL when the rules and the AI agree.

---

## 2. Technology stack

| Technology / framework | Purpose | Where it is used | Why it is required (from the implementation) |
|---|---|---|---|
| Python 3 (3.12 bytecode present in `__pycache__`) | Backend language | All of `server/`, `analysis/`, `data/`, `broker/`, `scripts/`, `tests/` | Numerical analysis with pandas/NumPy; ML libraries |
| FastAPI (`fastapi>=0.115`) | JSON API and static file server | `server/api.py` | Typed routes, `StreamingResponse` for chat, `StaticFiles` for the built frontend |
| Uvicorn (`uvicorn>=0.30`) | ASGI server | Run command `uvicorn server.api:app` | Serves the FastAPI app |
| pandas (`>=2.0`), NumPy | Tabular and numerical computation | Every analysis and data module | Price series, ratio tables, bond maths |
| yfinance (`>=0.2.50`) | Prices, fundamentals, analyst targets, FX rates, quarterly/annual financials | `data/market.py`, `broker/mock_zerodha.live_quotes` | Free source of NSE prices and company fundamentals |
| requests | HTTP client for NSE, Google News | `data/nse.py`, `data/nse_archive.py`, `data/news.py`, `data/universe.py`, `scripts/live_check.py` | Direct access to official NSE files and RSS |
| python-dotenv | Loads `.env`; writes the Kite token back to `.env` | `server/core.py`, `server/api.py:/callback`, `scripts/kite_login.py` | Configuration and secrets |
| Groq Python SDK (`groq>=0.30`) | LLM inference (`openai/gpt-oss-120b`, fallback `openai/gpt-oss-20b`), including Groq's built-in `browser_search` tool | `llm.py`, `chatbot.py` | AI analyst, peer search, screener translation, chat |
| Hugging Face Transformers (`>=4.40`) + PyTorch | Runs FinBERT `ProsusAI/finbert` locally (GPU if available) | `analysis/sentiment.py` | Finance-specific sentiment scoring |
| NLTK (`>=3.8`) | VADER sentiment, fallback when FinBERT cannot load | `analysis/sentiment._vader` | Keeps the app working without torch |
| kiteconnect (optional, commented in `requirements.txt`) | Zerodha Kite Connect login and holdings | `broker/kite.py` | Live Zerodha holdings |
| smartapi-python, pyotp (optional, **not listed** in `requirements.txt`) | Angel One SmartAPI login (PIN + TOTP) and holdings | `broker/angel.py` | Live Angel One holdings |
| React 18.3.1 + react-dom | Single-page UI | `web/src/` | Eight-page dashboard |
| TypeScript 5.5.4 | Typed frontend | `web/src/**/*.ts(x)` | `strict` mode in `web/tsconfig.json` |
| Vite 5.4.2 + `@vitejs/plugin-react` | Dev server (port 5173, proxies `/api`) and production build to `web/dist` | `web/vite.config.ts` | Fast dev loop; static bundle served by FastAPI |
| Recharts 2.12.7 | Charts (price, risk-return map, strategy curves) | `web/src/components/charts.tsx`, pages | Interactive charts |
| react-markdown 9.0.1 | Renders chat answers | `web/src/pages/Chat.tsx` | LLM answers are Markdown |
| pytest | Offline unit tests | `tests/test_analysis.py`, `pytest.ini` | 21 tests (all passing on 11 Nov 2026) |
| Google Fonts (Inter, JetBrains Mono) | Typography | `web/index.html` | UI styling |
| External data: NSE archives and APIs, Yahoo Finance, Google News RSS, Groq API, Kite Connect, Angel SmartAPI | Data and inference | See [Section 9](#9-apis-and-external-integrations) | All data is fetched live; nothing is hand-typed |
| Thesis toolchain: Node.js + `docx` library, Microsoft Word (COM), matplotlib, PyMuPDF | Builds `thesis/BTP_Thesis.docx/.pdf` and figures | `thesis/source/` | Not part of the application runtime |

No database server, message broker, container or cloud service is used by the application.

---

## 3. Project directory structure

Generated, cached and dependency directories (`__pycache__/`, `.pytest_cache/`, `web/node_modules/`,
`web/dist/`, the ~870 files under `data/cache/`) are summarised, not listed.

```
btp/
├── server/                     FastAPI layer (entry point of the running app)
│   ├── __init__.py             Sets KMP_DUPLICATE_LIB_OK before numpy/torch import (Windows OpenMP clash)
│   ├── api.py                  ★ Entry point: `app = FastAPI(...)`, every HTTP route, SPA hosting
│   ├── core.py                 Orchestration: loads .env, fetches data, runs analyses, TTL-caches results
│   └── util.py                 Thread-safe TTL cache, JSON cleaning (NaN -> null), ₹ / % formatting
├── llm.py                      Shared Groq client logic: model fallback list, complete_json, search_json
├── chatbot.py                  "Lens" chat assistant: system prompt, context fact sheet, streaming, offline fallback
├── broker/                     Holdings adapters (Adapter + Factory)
│   ├── __init__.py             get_broker(kind) factory: "mock" | "kite" | "angel"
│   ├── base.py                 Holding dataclass (Kite-compatible fields) and abstract Broker
│   ├── mock_zerodha.py         Simulated 8-stock account + live_quotes() (Yahoo prices for all brokers)
│   ├── kite.py                 Zerodha Kite Connect adapter (daily access token)
│   └── angel.py                Angel One SmartAPI adapter, wrapped in a read-only allowlist proxy
├── data/                       Data access layer: every function returns empty data instead of raising
│   ├── market.py               Yahoo Finance: prices, fundamentals (currency-normalised), FX, financials
│   ├── nse_archive.py          Official NSE files/APIs: bhavcopy, debt master, live bonds, integrated filings
│   ├── filings.py              Parses companies' XBRL result filings into quarterly/yearly revenue & profit
│   ├── bonds.py                Tax-free bond identification, ex-date detection, YTM, duration
│   ├── nse.py                  NSE corporate announcements + links to NSE / screener.in pages
│   ├── news.py                 Google News RSS headlines (last 30 days)
│   ├── universe.py             NSE index lists and EQUITY_L.csv: universe, validation, symbol normalisation
│   ├── peers.py                Curated peer groups + Yahoo-sector fallback mapping
│   ├── fixed_income.py         Candidate debt ETFs (validated against live prices at run time)
│   └── cache/                  Disk cache (git-ignored), see Section 10
├── analysis/                   Business logic (pure Python, no web framework imports)
│   ├── evidence.py             All sources -> short factual evidence sentences
│   ├── sentiment.py            FinBERT / VADER scoring and five-source fusion
│   ├── recommendation.py       Scorecard ①: five pillars, weights, BUY/HOLD/SELL thresholds
│   ├── ai_analyst.py           AI analyst ②: evidence prompt, citation validation, final-decision rule
│   ├── grounding.py            Numeric hallucination guard and per-point citation correction
│   ├── metrics.py              Return, volatility, max drawdown, beta, Sharpe, RSI
│   ├── peer_compare.py         Holding-level comparison table, buckets and comparison sentences
│   ├── peer_discovery.py       Candidate peers from 4 sources, LLM web search, validation, selection
│   ├── peer_pipeline.py        End-to-end peer run for one symbol
│   ├── peer_analysis.py        Full peer table (~25 ratios, multi-horizon risk/return), 3 x 3 grid, facts
│   ├── peer_ai.py              LLM peer verdict over computed facts (F1, F2 ...), grounded
│   ├── strategies.py           Six strategies, formation/test split, profile-based recommendation
│   ├── screener.py             Deterministic filter engine + LLM plain-English -> filter spec
│   └── screener_table.py       Full-universe screener table builder (background job)
├── web/                        React + TypeScript frontend (Vite)
│   ├── index.html, vite.config.ts, tsconfig.json, package.json
│   └── src/
│       ├── main.tsx            React root, SettingsProvider
│       ├── App.tsx             Top bar, navigation, settings menu, portfolio ticker, page switch
│       ├── router.ts           Hash router (#/peers/YESBANK)
│       ├── api.ts              fetch wrappers, in-memory GET memo, useApi hook
│       ├── settings.tsx        Broker source, tax slab, risk profile, theme (localStorage)
│       ├── types.ts, format.ts Shared types and ₹ / % formatting
│       ├── components/         charts.tsx (Recharts), ui.tsx (shared widgets), SymbolSearch.tsx
│       └── pages/              Overview, Stock, Peers, Screener, Strategies, Bonds, Sentiment, Chat
├── scripts/
│   ├── live_check.py           Independent end-to-end verifier against a running server and NSE data
│   └── kite_login.py           CLI for the daily Zerodha login (saves KITE_ACCESS_TOKEN to .env)
├── tests/test_analysis.py      21 offline unit tests
├── requirements.txt, pytest.ini, .env.example, .gitignore, README.md
├── thesis/                     B.Tech thesis, deck, figures and their build scripts (not runtime code)
├── thesis_materials/           Reference papers (PDF) cited in the thesis
├── hilabs/                     Unrelated product-case documents (not part of the application)
└── shot_test.png               Stray screenshot (not referenced by code)
```

**Core files and entry points**

| Kind | File |
|---|---|
| Application entry point | `server/api.py` (`app`) |
| Orchestration | `server/core.py` |
| Frontend entry point | `web/src/main.tsx` -> `App.tsx` |
| CLI entry points | `scripts/live_check.py`, `scripts/kite_login.py` |
| Configuration | `.env` / `.env.example`, `web/vite.config.ts`, `pytest.ini`, `web/tsconfig.json` |
| Shared utilities | `server/util.py`, `llm.py`, `analysis/metrics.py`, `analysis/grounding.py` |

---

## 4. High-level system architecture

The system is a **layered monolith**: one Python process serves both the JSON API and the built React bundle.
Inside the process, five logical layers separate *where data comes from* from *what is computed* and from *what an
LLM is allowed to say*.

| Layer | Responsibility | Modules |
|---|---|---|
| 1. Sources | Official NSE files and APIs, Yahoo Finance, Google News, broker APIs, Groq | external |
| 2. Ingestion, validation and caching | Fetch, normalise currency, validate tickers, pick consolidated vs standalone, disk + memory caches | `data/*`, `broker/*`, `server/util.ttl_cache` |
| 3. Deterministic analytics | Evidence, FinBERT sentiment, metrics, scorecard, peers, strategies, bonds, screener filters | `analysis/*` (except LLM callers), `data/bonds.py` |
| 4. Constrained LLM agents + guardrails | AI analyst, peer web-search agent, peer verdict, NL-to-filter, chat, all passed through `grounding` | `llm.py`, `chatbot.py`, `analysis/ai_analyst.py`, `peer_discovery.py`, `peer_ai.py`, `screener.py`, `grounding.py` |
| 5. Decision fusion and presentation | Dual-key rule, FastAPI JSON, React UI, independent verifier | `ai_analyst.combine`, `server/api.py`, `web/`, `scripts/live_check.py` |

```mermaid
flowchart TB
    subgraph L1["Layer 1 - External sources"]
        NSEA["NSE archives<br/>bhavcopy, DEBT.csv, index lists, EQUITY_L.csv"]
        NSEAPI["NSE web APIs<br/>live bonds, integrated filings XBRL, announcements"]
        YF["Yahoo Finance<br/>prices, fundamentals, FX, analyst targets"]
        GN["Google News RSS"]
        BRK["Broker APIs<br/>Zerodha Kite, Angel One SmartAPI"]
        GROQ["Groq API<br/>gpt-oss-120b / 20b, browser_search"]
        HF["Hugging Face Hub<br/>ProsusAI/finbert weights"]
    end

    subgraph L2["Layer 2 - Ingestion, validation and caching"]
        BROKER["broker/*<br/>Holding objects"]
        MARKET["data/market.py<br/>currency normalisation"]
        ARCH["data/nse_archive.py"]
        FIL["data/filings.py<br/>XBRL parser"]
        UNI["data/universe.py<br/>ticker validation"]
        NEWS["data/news.py, data/nse.py"]
        DISK[("data/cache/<br/>disk cache")]
        TTL[("server/util.ttl_cache<br/>in-memory TTL cache")]
    end

    subgraph L3["Layer 3 - Deterministic analytics"]
        EVID["evidence.py"]
        SENT["sentiment.py<br/>FinBERT + fusion"]
        MET["metrics.py"]
        REC["recommendation.py<br/>Scorecard 1"]
        PEER["peer_compare.py, peer_analysis.py"]
        STRAT["strategies.py"]
        BOND["data/bonds.py<br/>YTM engine"]
        SCRN["screener.py, screener_table.py"]
    end

    subgraph L4["Layer 4 - Constrained LLM agents"]
        LLM["llm.py<br/>complete_json, search_json"]
        AIA["ai_analyst.py<br/>AI analyst 2"]
        PDISC["peer_discovery.py<br/>web-search agent"]
        PAI["peer_ai.py"]
        CHAT["chatbot.py"]
        GRD["grounding.py<br/>numeric guard"]
    end

    subgraph L5["Layer 5 - Decision and presentation"]
        COMB["ai_analyst.combine<br/>dual-key rule"]
        CORE["server/core.py"]
        API["server/api.py<br/>FastAPI"]
        UI["web/ React SPA"]
        LC["scripts/live_check.py"]
    end

    BRK --> BROKER
    YF --> MARKET
    NSEA --> ARCH
    NSEA --> UNI
    NSEAPI --> ARCH
    NSEAPI --> NEWS
    GN --> NEWS
    ARCH --> FIL
    ARCH --> BOND
    MARKET --- DISK
    ARCH --- DISK
    UNI --- DISK
    HF --> SENT

    BROKER --> CORE
    MARKET --> CORE
    FIL --> CORE
    NEWS --> CORE
    CORE --> EVID --> SENT --> REC
    MET --> REC
    PEER --> REC
    CORE --> PEER
    CORE --> STRAT
    BOND --> STRAT
    BOND --> PEER

    AIA --> LLM
    PDISC --> LLM
    PAI --> LLM
    SCRN --> LLM
    CHAT --> GROQ
    LLM --> GROQ
    AIA --> GRD
    PAI --> GRD
    PDISC --> UNI

    REC --> COMB
    AIA --> COMB
    COMB --> CORE
    CORE --- TTL
    CORE --> API
    API --> CHAT
    API --> GRD
    API --> SCRN
    API -->|"JSON / text stream"| UI
    LC -->|"HTTP"| API
    LC -->|"independent download"| NSEA
```

**Communication mechanisms.** Inside the process, modules call each other directly (synchronous Python calls),
with `ThreadPoolExecutor` fan-out for I/O-bound downloads and two kinds of background threads: FinBERT warm-up at
start-up, and the screener-table build job. Browser and server talk over HTTP JSON, except chat, which streams
`text/plain` and appends a fact-check record after a `\x1e` separator.

**Storage.** There is no database. Data lives in (a) the disk cache under `data/cache/`, (b) the in-memory TTL
caches created by `@ttl_cache`, and (c) module-level dictionaries in `server/core.py` and `server/api.py`
(see [Section 10](#10-data-storage-architecture)). The browser keeps settings in `localStorage` and a per-URL
response memo in memory.

---

## 5. Component-level architecture

### 5.1 API layer - `server/api.py`

- **Purpose.** Defines every HTTP route, shapes analysis results into UI-ready JSON, hosts the built SPA.
- **Key functions.** `J()` (JSON response through `util.clean`), `nocite()` (strips web-search citation marks
  such as `【1†L40-L42】`), `_portfolio()` (maps `core.NoHoldings` to 409 and other failures to 503),
  route handlers listed in [Section 9.1](#91-internal-api-exposed-by-the-server), `_chat_context()` (builds the chat
  fact sheet input), `_build_table()` (background screener job), `spa()` (SPA fallback).
- **State.** `_TABLES` (screener job status per universe) guarded by `_TABLE_LOCK`; `SLABS`, `SCREEN_COLS`, `SCOPES`.
- **Start-up.** `@app.on_event("startup") _warm()` starts a daemon thread that loads FinBERT
  (`core.warm_sentiment` -> `sentiment.engine_name` -> `_finbert`).
- **Dependencies.** `server.core`, `server.util`, `chatbot`, `llm`, most `analysis` modules, `data.bonds`,
  `data.market`, `data.nse`, `data.nse_archive`, `data.universe`.
- **Design note.** Importing `server.core` first is deliberate (`# noqa: F401`): it loads `.env` and puts the
  project root on `sys.path` before `chatbot`, `llm`, `analysis` and `data` are imported.

### 5.2 Orchestration - `server/core.py`

- **Purpose.** The non-UI "brain": loads holdings and market data, runs every per-stock analysis and caches it.
- **Main functions.**

| Function | Cache TTL | What it does |
|---|---|---|
| `load_holdings(source)` | 15 min | `broker.get_broker(source).holdings()` -> list of dicts + broker name |
| `load_universe(symbols)` | 30 min | 1-year price history for holdings, curated peers and `^NSEI`; fundamentals (`market.get_infos`) |
| `load_news(pairs)` | 30 min | Google News headlines for each holding, 6 threads |
| `official_results(symbol)` | 6 h | `filings.results` (NSE XBRL) |
| `load_financials(symbol)` | 6 h | NSE-filed quarterly/yearly frames; Yahoo fallback when NSE has none (or fewer than 2 years) |
| `load_company_data(symbols)` | 1 h | Financials + NSE announcements per holding, 6 threads |
| `analyze(symbol, ...)` | (inside cached callers) | Peers -> comparison table -> risk/return -> evidence -> sentiment -> scorecard |
| `portfolio(source)` | 30 min | Everything above for all holdings; raises `NoHoldings` if empty |
| `analyze_any(symbol)` | 30 min | Same analysis for a stock that is not held |
| `get_analysis(symbol, source)` | - | Held analysis + position row, else `analyze_any` |
| `bonds(slab)` / `bonds_all(slab)` | 1 h / 30 min | Comparison-set bonds / every tax-free bond with status |
| `crosscheck(symbol, off)` | - | Yahoo vs NSE-filing revenue and profit per quarter (% difference) |
| `comparison_for(a, slab)` | - | Adds bond rows to the peer table, buckets alternatives, writes comparison lines |
| `ai_opinion(a, position, slab)` | `AI_OPS` dict | Calls `ai_analyst.second_opinion`; never raises (returns `(None, error)`) |
| `final_call(a)` | - | `ai_analyst.combine(scorecard action, cached AI action)` |
| `strategy_set(source, slab)` | 30 min | `strategies.build(...)` for the portfolio |
| `peer_run(symbol, slab, use_web)` | 1 h | `peer_pipeline.run(...)` |

- **Single-user state.** `AI_OPS` (symbol -> (evidence key, opinion)), `PEER_FACTS` (symbol -> fact lines fed to
  chat), `PEER_AI` ((symbol, horizon, n facts, first fact) -> peer verdict). An AI opinion is reused only while the
  stock's evidence texts are unchanged (`cached_opinion` compares `evidence_key`).
- **`_Holder` trick.** `_sentiment(symbol, texts, _Holder(ev))` keys the sentiment cache on the evidence *texts*
  while passing the unhashable evidence list through a wrapper whose hash is constant.

### 5.3 Utilities - `server/util.py`

- `_TTLCache` / `ttl_cache(seconds)`: per-key locks so concurrent requests for the same key compute once; a global
  `_REGISTRY` lets `clear_all_caches()` (the **Refresh** button and the Kite callback) empty every cache.
- `clean()`: converts NumPy, pandas, NaN/inf, timestamps and tuple keys into JSON-safe values.
- Formatting: `inr()` (Indian digit grouping), `crore()`, `pct()`, `num()`, `series_points()`.
- `check_text()`: converts a grounding result into `{status: ok|warn|none, text, unverified}` for the UI.

### 5.4 Broker adapters - `broker/`

- `Holding` (`base.py`): `tradingsymbol, exchange, quantity, average_price, last_price, close_price, product`
  plus derived `invested, current_value, pnl, pnl_pct, day_change, day_change_pct, yf_symbol`. Field names mirror
  Kite's `holdings()` response.
- `get_broker(kind)` (`__init__.py`): `"angel"` -> `AngelBroker`, `"kite"` -> `KiteBroker`, anything else ->
  `MockZerodhaBroker`.
- `MockZerodhaBroker`: eight real NSE stocks (YESBANK, IDEA, SUZLON, JPPOWER, RPOWER, SOUTHBANK, TRIDENT, HCC) with
  made-up quantities and buy prices; prices from `live_quotes()` with an offline snapshot fallback.
- `KiteBroker`: needs `KITE_API_KEY` and a daily `KITE_ACCESS_TOKEN`; strips NSE series suffixes (`IDEA-BE`);
  adds `t1_quantity`; raises `KiteNotConnected` on missing or expired tokens. Prices come from Yahoo
  (`live_quotes`) because the free Kite plan has no market data.
- `AngelBroker`: logs in with client code, PIN and TOTP (session reused for 6 h behind a lock). The SDK client is
  wrapped in `ReadOnlyAngel`, which only exposes `holding, allholding, position, getProfile, refresh_token`; any
  other attribute (order placement, etc.) raises `PermissionError`.

### 5.5 Data access layer - `data/`

| Module | Key functions | Inputs -> outputs | Notes |
|---|---|---|---|
| `market.py` | `get_history`, `get_info`, `get_info_cached`, `get_infos(_cached)`, `fx_rate`, `get_financials`, `get_quarterly` | NSE symbols -> price DataFrame / info dict / financial frames | Appends `.NS`; benchmark `^NSEI`; converts reporting-currency amounts (e.g. Infosys in USD) to INR at Yahoo FX, or blanks them; info cached 12 h on disk (`info_v2/`); retries symbols Yahoo refused |
| `nse_archive.py` | `bhavcopy`, `bhavcopy_history`, `debt_master`, `live_bonds`, `filings_index`, `fetch_text` | Dates / symbols -> DataFrames, JSON | Browser-like headers; every function returns empty data on failure; past bhavcopies and XBRL documents cached forever |
| `filings.py` | `parse_xbrl`, `results`, `quarterly_frame`, `yearly_frame` | XBRL text -> revenue/profit (₹ crore) per period with filing links | Consolidated if the latest period has it, else standalone, never mixed; banks use `Income`; skips a zero "attributable to owners" field; records exceptional items and pre-exceptional profit |
| `bonds.py` | `load_all`, `load`, `detect_ex_date`, `cash_flows`, `irr`, `modified_duration`, `tax_equivalent_yield` | NSE history + master + live quotes -> bond table with `status` | See [Section 8.3](#83-tax-free-bond-pipeline) |
| `nse.py` | `announcements`, `company_page`, `filings_page`, `screener_page` | symbol -> latest 10 announcements | One ordinary request; returns `[]` if NSE declines |
| `news.py` | `headlines`, `search_name` | symbol, company name -> up to 25 headlines (30 days) | Strips " - Source" suffix; newest first |
| `universe.py` | `index_universe`, `all_listed`, `is_listed`, `industry_of`, `same_industry`, `in_scope`, `normalize` | NSE CSVs -> universe tables | 24 h disk cache; last good copy used offline; removes `DUMMY*` rows |
| `peers.py` | `peers_for`, `group_for` | symbol, Yahoo sector -> curated group and peers | Eight curated groups |
| `fixed_income.py` | `DEBT_ETF_CANDIDATES`, `MIN_DAYS = 200` | - | Liquid ETF `LIQUIDBEES` excluded on purpose (price never moves) |

### 5.6 Evidence and sentiment - `analysis/evidence.py`, `analysis/sentiment.py`

- `evidence.collect(info, rr, bench_1y, quarterly, yearly, headlines, filings)` returns items
  `{source, text, date, link, method}` from five sources (`news`, `financials`, `price`, `analysts`, `filings`).
  Only **direction-of-change** statements are verbalised ("Quarterly net profit fell 45% year-on-year"), because
  FinBERT misreads level comparisons. When exceptional items are at least 25% of a quarter's profit, the sentence
  states the pre-exceptional figure. Procedural filings (trading window, newspaper ads, analyst-meet schedules)
  are `method="routine"` and not scored; the analyst consensus rating is `method="rule"` with a fixed score.
- `sentiment.score_texts` runs FinBERT (`top_k=None`, batch 16, max length 128) and returns
  `score = P(positive) - P(negative)`; falls back to VADER plus a finance lexicon, and finally to the lexicon alone.
- `sentiment.analyze_all(evidence)` averages per source (news uses linearly decaying weights, newest first), then
  fuses with `SOURCE_WEIGHTS = news 0.35, financials 0.25, price 0.15, analysts 0.15, filings 0.10`,
  renormalised over the sources that have data. Labels: `>= +0.15` Positive, `<= -0.15` Negative.

### 5.7 Scorecard ① - `analysis/recommendation.py`

- `evaluate(info, rr, peer_med, sentiment, bench_ret_6m, is_bank)` returns a `Verdict(action, score, confidence,
  pillars, summary)`; each `Pillar` has a score and a list of `(tone, reason)` pairs.
- Weights: `valuation 0.15, health 0.20, trend 0.10, risk 0.15, sentiment 0.40`, renormalised over pillars with data.
- Thresholds: `BUY_AT = 62`, `SELL_BELOW = 45` on the score rounded to one decimal. Confidence: High with all five
  pillars, Medium with at least three, Low otherwise.
- Banks: debt/equity is not used in the health pillar (`is_bank` when the curated group is "Banks").

### 5.8 AI analyst ② and the decision rule - `analysis/ai_analyst.py`

- `build_prompt` numbers every evidence line (`E1, E2, ...`), including the FinBERT label of each item, the
  scorecard and the peer/bond comparison lines.
- `second_opinion` calls `llm.complete_json`, validates `action` in `BUY/HOLD/SELL` (else raises `LLMError`), and
  passes positives and negatives through `_clean_points`: points without valid citations are dropped; each number
  must appear in the evidence the point cites (`grounding.recite` adds the right ID when the number sits in
  another line, drops the point when it is nowhere). `better_alternative` is blanked unless its first word appears
  in the prompt. The full text is then checked by `grounding.verify`.
- `combine(scorecard, ai)`: agree -> that action; one HOLD -> HOLD "leaning" the other way; BUY vs SELL -> HOLD
  "Conflicting"; no AI opinion -> scorecard action with "AI opinion pending".

### 5.9 Grounding guard - `analysis/grounding.py`

- `extract_numbers` classifies every number by kind (`pct`, `points`, `inr`, `x`, `plain`) and scale (lakh/crore).
- `verify(llm_text, source_text)` accepts a claim only if a source number of a **compatible unit** is within 2%
  relative or within the claim's rounding; signs are ignored; for percentages, differences of two % figures on
  the **same source line** also count; years 1990-2100 and small counts (<= 12) are skipped.
- `recite(text, cites, facts, whole_source)` is the per-point citation check used by the AI analyst and peer verdict.

### 5.10 Peer discovery and analysis - `peer_discovery.py`, `peer_pipeline.py`, `peer_analysis.py`, `peer_ai.py`, `peer_compare.py`

- `peer_compare` (portfolio-level): one-year table for a holding and its curated peers, `bucketize` into
  "lower risk, higher return", "lower risk, similar return", "slightly more risk, better return", and
  `comparison_lines` used by the AI analyst and chat.
- `peer_discovery.candidates` merges four sources (NSE industry, curated group, LLM with live web search, LLM
  debt-ETF suggestions). Every LLM ticker passes `resolve_symbol` against NSE's `EQUITY_L.csv` (by symbol, else by
  company name); failures go to `dropped`. LLM responses are cached on disk for 7 days (1 day for fallback-model or
  no-web results). `verify_uncertain` asks the LLM to confirm cross-sector suggestions against business
  descriptions; `select_peers` keeps validated AI/curated peers with prices and fills from the same NSE/Yahoo
  industry by size, plus the three largest names.
- `peer_pipeline.run` (see [Section 8.2](#82-peer-analysis-pipeline)) produces the full table.
- `peer_analysis.build` computes 1M-5Y returns, volatility, downside deviation, drawdown, beta, Sharpe, Sortino,
  Calmar and about 25 ratios with percentile ranks and a `peer_score`. `classify` and `grid` place every
  alternative on the 3 x 3 grid (risk ratio 0.90-1.10 = similar; return within ±4 points = similar);
  `explain` and `fact_lines` produce text from numbers only.
- `peer_ai.analyse(target, facts)` asks the LLM for a verdict citing `F1, F2 ...`; uncited or ungrounded points are
  dropped or re-cited.

### 5.11 Strategies - `analysis/strategies.py`

Six strategies on the same money: keep as is; upgrade each holding to its best Sharpe peer (chosen on the
**formation** period only); half in the top-3 tax-free bonds; 80% bonds; sector leaders equal-weighted; exit
SELL-rated stocks into bonds (marked not back-testable). `_evaluate` measures volatility, the last
`TEST_DAYS = 126` trading days' return and drawdown, past-year return (labelled hindsight), bond income and
concentration. `recommend(strats, profile)` picks within the profile's volatility band
(Conservative 0-12%, Balanced 10-25%, Growth 18%+) by best out-of-sample test result, and explains why with
computed numbers.

### 5.12 Screener - `analysis/screener.py`, `analysis/screener_table.py`

- `screener.apply(df, spec)` applies `industries`, `filters` (`> >= < <= = between`), `sort_by`, `limit`
  deterministically. `nl_to_spec(query, industries)` asks the LLM for a spec and **drops** any field, operator or
  industry that is not in the known lists.
- `screener_table.build_table(universe, progress)` fetches fundamentals in chunks of 30 and three years of OHLCV,
  computes ratios and price stats, ranks, SEBI-style market-cap buckets (1-100 large, 101-250 mid, 251-500 small)
  and distance from 52-week high/low. It runs as a background job behind `/api/screener/table`.

### 5.13 LLM gateway and chat - `llm.py`, `chatbot.py`

- `llm.MODELS = [GROQ_MODEL?, "openai/gpt-oss-120b", "openai/gpt-oss-20b"]`; `complete_json` uses JSON mode,
  temperature 0.2, timeout 90 s, SDK retries 3, and tries every model twice; authentication and network errors
  stop immediately. `search_json` uses the `browser_search` tool (`tool_choice="required"`), records the queries
  the model actually ran, and parses JSON from fenced or prose output.
- `chatbot.stream_answer` builds the system prompt plus a Markdown fact sheet (`render_context`): full detail only
  for the stock the question mentions or the "Focus on" stock (at most two), brief blocks for the rest, peer facts
  trimmed to 6,000 characters, then streams from Groq with model fallback. Without a key or on failure it yields a
  warning plus `fallback_answer` (rule-based answers about risk, best/worst holdings, signals and bonds).

### 5.14 Frontend - `web/src`

- `App.tsx`: navigation (Portfolio, Stock, Peers, Screener, Strategies, Tax-free bonds, Sentiment, Ask AI), a
  settings pop-over (broker source, tax slab, risk profile, theme), a live portfolio ticker and the **Refresh**
  button (`POST /api/refresh`, then clears the memo and remounts).
- `router.ts`: hash routes such as `#/peers/YESBANK`. `api.ts`: `get`/`post`, `ApiError` carrying FastAPI's
  `detail`, `useApi` hook with an in-memory memo so revisiting a page is instant.
- `settings.tsx`: settings persisted in `localStorage` under `portfolio-lens-settings` (defaults
  `source: "kite"`, `slab: 30`, `profile: "Balanced"`, `theme: "dark"`).
- Pages call the endpoints listed in [Section 9.1](#91-internal-api-exposed-by-the-server); `Chat.tsx` reads the
  streamed body and splits it on `\x1e` to separate the answer from the fact-check JSON; `Screener.tsx` polls
  `/api/screener/table` until `status == "ready"`, then filters, sorts and pages in the browser.

### 5.15 Verification - `scripts/live_check.py`, `tests/test_analysis.py`

- `live_check.py` calls the running API and independently downloads NSE's latest bhavcopy and debt master. It
  checks portfolio prices against bhavcopy closes, re-derives stock results from XBRL, sentiment fusion, AI
  citations (`grounding`), bond inputs and yields (its own `solve_yield`), peer listing and grid placement, peer AI
  output, chat grounding, and edge cases (unknown symbols, `M&M`, `BAJAJ-AUTO`, missing broker credentials, bogus
  screener fields). Prints PASS/WARN/FAIL and exits 1 on any FAIL; `--no-llm` skips Groq calls.
- `tests/test_analysis.py`: 21 offline tests covering P&L maths, metrics, buckets, bond TEY/IRR/duration, ex-date
  detection, XBRL parsing, exceptional-item evidence, sentiment, verdict extremes, grounding, citation dropping,
  the final-decision rule, strategy hindsight protection, peer grid, ratios and reasons, screener validation,
  LLM symbol validation and lender-vs-industrial peer filtering.

```mermaid
flowchart LR
    subgraph Browser
        APP["App.tsx"] --> PAGES["pages/*"]
        PAGES --> APIH["api.ts useApi"]
        APP --> SET["settings.tsx"]
    end
    APIH -->|"GET/POST /api/*"| ROUTES["server/api.py routes"]
    ROUTES --> CORE["server/core.py"]
    ROUTES --> CHATB["chatbot.py"]
    ROUTES --> SCR["analysis/screener*.py"]
    ROUTES --> PAN["analysis/peer_analysis.py"]
    CORE --> BRK["broker/*"]
    CORE --> DATA["data/*"]
    CORE --> EVI["evidence.py"] --> SEN["sentiment.py"]
    CORE --> RECO["recommendation.py"]
    CORE --> AIAN["ai_analyst.py"]
    CORE --> PPIPE["peer_pipeline.py"] --> PDISC["peer_discovery.py"]
    PPIPE --> PAN
    CORE --> STR["strategies.py"]
    AIAN --> GRD["grounding.py"]
    ROUTES --> PAI["peer_ai.py"] --> GRD
    AIAN --> LLMM["llm.py"]
    PDISC --> LLMM
    PAI --> LLMM
    SCR --> LLMM
    CHATB --> GROQ[("Groq API")]
    LLMM --> GROQ
    ROUTES --> GRD
```

---

## 6. Application workflow

1. **Initialisation.** `uvicorn server.api:app` imports `server/__init__.py` (sets `KMP_DUPLICATE_LIB_OK`), then
   `server/core.py`, which inserts the project root on `sys.path` and calls `load_dotenv(ROOT / ".env")`. The
   module imports `chatbot`, `llm`, `analysis.*` and `data.*`. If `web/dist` exists, `/assets` is mounted and the
   SPA catch-all route registered.
2. **Start-up hook.** `_warm()` loads FinBERT in a daemon thread (first run downloads about 440 MB).
3. **Configuration.** `.env` values are read lazily with `os.getenv` (Groq key per call, broker credentials when a
   broker is constructed). The browser sends its settings (`source`, `slab`, `profile`) as query parameters.
4. **Authentication.** There is **no user authentication** on the API. Broker authentication is per broker:
   Kite via the OAuth-style redirect (`/api/kite/login` -> Zerodha -> `/callback`), Angel One via PIN + TOTP in code.
5. **Request handling.** The SPA calls `/api/...`; handlers normalise symbols (`universe.normalize`) and delegate
   to `server/core.py`.
6. **Business logic.** `core.portfolio` / `core.get_analysis` run data loading and analysis (cached).
7. **External calls.** Yahoo Finance, NSE, Google News and broker APIs during data loading; Groq only when an LLM
   feature is invoked (AI opinion, peer search/verdict, screener translation, chat).
8. **Response generation.** Handlers shape results and return `J(...)` (cleaned JSON) or a `StreamingResponse`.
9. **Error handling.** Domain errors become HTTP errors with readable `detail` messages; data-layer failures return
   empty data so pages degrade gracefully (see [Section 13](#13-error-handling-logging-and-monitoring)).

```mermaid
sequenceDiagram
    autonumber
    actor U as Investor
    participant UI as React SPA
    participant API as server/api.py
    participant CORE as server/core.py
    participant BR as broker
    participant DATA as data layer
    participant AN as analysis layer
    participant G as Groq

    U->>UI: open #/stock/YESBANK
    UI->>API: GET /api/stock/YESBANK?source=kite
    API->>CORE: get_analysis("YESBANK", "kite")
    CORE->>CORE: portfolio(source) [TTL 30 min]
    CORE->>BR: get_broker(source).holdings()
    BR-->>CORE: Holding list
    CORE->>DATA: load_universe, load_news, load_company_data
    DATA-->>CORE: prices, infos, headlines, XBRL results, announcements
    CORE->>AN: analyze(): peers, metrics, evidence, FinBERT, scorecard
    AN-->>CORE: verdict + sentiment + peer table
    CORE-->>API: analysis, held position
    API->>CORE: load_financials, crosscheck, load_announcements
    API-->>UI: JSON (verdict, pillars, final decision, prices, financials, filings)
    U->>UI: click "Get AI analyst opinion"
    UI->>API: POST /api/ai-opinion/YESBANK
    API->>CORE: ai_opinion(analysis, position, slab)
    CORE->>AN: ai_analyst.second_opinion()
    AN->>G: chat.completions (JSON mode)
    G-->>AN: action, points with evidence IDs
    AN->>AN: drop uncited points, recite, grounding.verify
    AN-->>CORE: opinion (cached in AI_OPS)
    CORE-->>API: opinion, final_call = combine(scorecard, AI)
    API-->>UI: opinion, fact-check, final decision
```

---

## 7. End-to-end data flows

### 7.1 Holdings and portfolio valuation

- **Source:** broker API (Kite, Angel) or `SIMULATED_PORTFOLIO`.
- **Ingestion:** `Broker.holdings()`; prices replaced by Yahoo last/previous close (`live_quotes`).
- **Validation:** non-positive quantities skipped; series suffixes stripped.
- **Transformation:** `Holding.to_dict()` adds invested, value, P&L and day change; `core.portfolio` builds a
  DataFrame with company short names.
- **Output:** `/api/portfolio` totals, holding rows (with scorecard, AI and final call) and a portfolio-vs-NIFTY
  index chart rebased to 100.

### 7.2 Evidence -> sentiment -> decision (per stock)

```mermaid
flowchart LR
    N["Google News<br/>30 days"] --> EV
    F["NSE announcements"] --> EV
    X["NSE XBRL results<br/>or Yahoo fallback"] --> EV
    P["Yahoo prices vs NIFTY 50"] --> M["metrics.risk_return"] --> EV
    A["Yahoo analyst target and rating"] --> EV
    EV["evidence.collect<br/>factual sentences"] --> FB["FinBERT score per sentence"]
    FB --> FUS["per-source average, weighted fusion"]
    FUS --> SC["Scorecard 1<br/>5 pillars"]
    I["Yahoo fundamentals<br/>currency-normalised"] --> SC
    PM["peer medians"] --> SC
    M --> SC
    SC --> V["Verdict BUY/HOLD/SELL"]
    EV --> PR["numbered prompt E1..En"]
    SC --> PR
    CMP["peer + bond comparison lines"] --> PR
    PR --> LLM["AI analyst 2<br/>Groq gpt-oss"]
    LLM --> GR["citation check + grounding.verify"]
    GR --> OP["Opinion"]
    V --> CB["combine()"]
    OP --> CB
    CB --> FD["Final decision"]
```

### 7.3 Peer analysis (any NSE stock)

Source: NSE index lists, Yahoo info, Groq web search, curated groups -> validation against `EQUITY_L.csv` and price
history -> 5-year prices and fundamentals -> `peer_analysis.build` (plus debt ETFs and tax-free bonds) ->
`classify`/`grid` -> `/api/peers/{symbol}` JSON (map points, grid cells with reasons, ratio groups, ranks,
discovery log) -> optional `/ai` verdict over `fact_lines`. `PEER_FACTS` are stored for the chat.

### 7.4 Tax-free bonds

NSE bhavcopies (400 calendar days, bond series `N*`) + `DEBT.csv` + live bond quotes -> name filter
`TAX FREE|TAXFREE|TF` -> per-bond price, ex-date detection, cash flows, YTM, duration -> `status` -> comparison set
(`status == "ok"` and traded on at least 3 of the last 20 days) -> peer tables, strategies, chat context and
`/api/bonds`.

### 7.5 Chat

Question + history + settings -> `_chat_context` (portfolio, holdings with scorecard, sentiment, AI view, final
decision, comparison lines, bonds, strategies, peer facts) -> `chatbot.render_context` (size-limited Markdown) ->
Groq stream -> browser; after the stream ends, `grounding.verify(answer, context + question)` -> `\x1e` + JSON.

### 7.6 Screener

`index_universe` -> scope filter -> background `build_table` (fundamentals + prices) -> `_TABLES[scope]` -> browser
filtering. Alternatively `/api/screener/run` applies a spec server-side over `_screen_data`, and
`/api/screener/translate` turns English into that spec.

```mermaid
flowchart TB
    subgraph Sources
        S1["Broker"]
        S2["Yahoo Finance"]
        S3["NSE archives / APIs"]
        S4["Google News"]
        S5["Groq"]
    end
    subgraph Storage
        D1[("data/cache disk")]
        D2[("TTL caches")]
        D3[("AI_OPS, PEER_FACTS, PEER_AI, _TABLES")]
    end
    S1 --> HOLD["Holdings"]
    S2 --> D1
    S3 --> D1
    D1 --> PX["Prices, infos, filings, bonds"]
    S4 --> NEWS["Headlines"]
    HOLD --> AN["core.analyze"]
    PX --> AN
    NEWS --> AN
    AN --> D2
    AN --> OUT1["/api/portfolio, /api/stock, /api/sentiment"]
    S5 --> AI["AI opinion, peer verdict, NL filters, chat"]
    AI --> D3
    PX --> BOND["bonds.load_all"] --> D2
    BOND --> OUT2["/api/bonds, /api/strategies, peer grid"]
    D3 --> OUT3["chat context, /api/peers, /api/screener/table"]
```

---

## 8. Pipeline architecture

The project has no ETL scheduler, message queue or cron job. It does contain several on-demand, multi-stage
pipelines triggered by HTTP requests (and one background job).

### 8.1 Stock decision pipeline

- **Trigger:** first request needing `core.portfolio(source)` or `core.analyze_any(symbol)`; AI stage on
  `POST /api/ai-opinion/{symbol}` (the Overview page can request it for all holdings, one after another).
- **Stages:** holdings -> universe prices/infos -> news + company data (parallel, 6 threads) -> `analyze()` per
  holding (peer table, medians, risk-return, evidence, FinBERT, scorecard) -> optional AI analyst -> `combine`.
- **Intermediate outputs:** evidence list, sentiment dict, `Verdict`, comparison table.
- **Storage:** TTL caches (30 min), `AI_OPS`.
- **Failure handling:** empty data degrades individual pillars (renormalised weights); Yahoo outage raises
  `RuntimeError` -> 503; AI failures return an error string, never an exception.

### 8.2 Peer analysis pipeline

```mermaid
flowchart TB
    T["Trigger: GET /api/peers/{symbol}"] --> C{"core.peer_run cached?<br/>TTL 1 h"}
    C -->|yes| OUT
    C -->|no| I["market.get_info_cached(symbol)"]
    I --> PAR["parallel"]
    PAR --> CAN["peer_discovery.candidates"]
    PAR --> MP["5-year prices: symbol + NIFTY 50"]
    CAN --> S1["NSE industry members"]
    CAN --> S2["curated group"]
    CAN --> S3["_ask_llm: disk cache 7 d<br/>else search_json with browser_search<br/>else complete_json from knowledge"]
    S3 --> V["resolve_symbol vs EQUITY_L.csv<br/>failures to dropped"]
    S1 --> SL["shortlist_for_fetch<br/>all strong + 60 industry"]
    S2 --> SL
    V --> SL
    SL --> INF["get_infos_cached"]
    INF --> VU["verify_uncertain<br/>LLM business-description check"]
    VU --> PRE["select_peers pre-filter"]
    PRE --> PX["5-year prices for peers + debt ETFs"]
    PX --> HAVE["keep series with 120+ days<br/>ETFs with 200+ days"]
    HAVE --> SEL["select_peers final, max 15"]
    SEL --> B["peer_analysis.build<br/>+ tax-free bond rows"]
    MP --> B
    B --> OUT["table, steps, dropped"]
    OUT --> G["classify + grid 3 x 3"]
    G --> J["/api/peers JSON"]
    J --> AIQ{"user asks AI verdict?"}
    AIQ -->|POST /ai| PAI["peer_ai.analyse over F1..Fn<br/>recite + verify"]
```

- **Retries/fallbacks:** web search -> knowledge-only -> stale cached result -> no LLM peers; each model gets two
  attempts. `POST /api/peers/{symbol}/rerun` deletes the disk cache entry and clears `core.peer_run`.
- **Final outputs:** risk-return map, grid cells with computed reasons, ratio tables, ranks, discovery log,
  performance series (`/performance`), news with FinBERT scores (`/news`).

### 8.3 Tax-free bond pipeline

```mermaid
flowchart LR
    T["Trigger: core.bonds / core.bonds_all<br/>TTL 1 h / 30 min"] --> H["bhavcopy_history 400 days, series N*<br/>6 threads, past days cached forever"]
    T --> MS["debt_master DEBT.csv<br/>cached 24 h"]
    T --> LV["live_bonds<br/>cached 10 min"]
    H --> TF["filter FinInstrmNm by TAX FREE / TF"]
    TF --> G["group by symbol + series"]
    MS --> G
    G --> M{"in master and<br/>coupon, face, maturity ok?"}
    M -->|no| ST1["status: matured / missing"]
    M -->|yes| PR["price: live quote if traded today<br/>else last bhavcopy close"]
    LV --> PR
    PR --> AGE{"price age <= 21 days?"}
    AGE -->|no| ST2["status: too old"]
    AGE -->|yes| EX["detect_ex_date<br/>drop of 0.6-1.5 x coupon"]
    EX --> OK{"ex-date found, next ex-date<br/>beyond 12-day guard?"}
    OK -->|no| ST3["status: reason"]
    OK -->|yes| YTM["cash_flows + irr bisection<br/>settle T+1"]
    YTM --> SENS{"YTM moves <= 0.5 pp<br/>if ex-date shifts ±45 d?"}
    SENS -->|no| ST4["status: too sensitive"]
    SENS -->|yes| RES["ytm, TEY = ytm / (1 - slab),<br/>duration, price swing = dur x 0.75 pp"]
    RES --> SET["load(): status ok and traded 3 of 20 days"]
```

### 8.4 Screener table background job

- **Trigger:** `GET /api/screener/table?scope=...` when no job exists, the job is older than 6 h, it errored, or
  `refresh=true`.
- **Execution:** a daemon thread runs `_build_table(scope)` -> `screener_table.build_table` with a progress
  callback updating `done/total/phase`; the browser polls until `status == "ready"`.
- **Failure handling:** exceptions set `status="error"` with the message; the next request starts a fresh build.
  Only one build per scope runs at a time (`_TABLE_LOCK`). Previous rows are kept while rebuilding.

### 8.5 Strategy evaluation pipeline

- **Trigger:** `/api/strategies`, `/api/bonds` (needs the "keep" volatility) and chat context.
- **Stages:** portfolio prices -> formation (all but last 126 days) / test (last 126 days) split -> six strategies
  -> `_evaluate` -> `recommend(profile)`.
- **Output:** table, recommendation with reasons, test curves for "keep", the recommended strategy and up to one more.

### 8.6 Thesis build pipeline (repository tooling, not runtime)

`thesis/source/build.js` (Node + `docx`) generates the thesis document from inline content and images, then
`finalize.ps1` opens it in Microsoft Word through COM to build the contents, list of figures and tables, and to
export the PDF. Figure scripts: `diagrams.py`, `diagram_pipeline.py`, `results_figs.py`, `crop_figs.py`. Older
`augment_*.py`, `apply_v3.py`, `fix*.py`, `restructure.py`, `elsevier.py` are one-off patch scripts that were
already applied to `build.js`. Note: `build.js` reads images from `thesis/source/img/`, which is not present in the
repository; the figures live in `thesis/figures/` and must be copied there before a build.

---

## 9. APIs and external integrations

### 9.1 Internal API exposed by the server

All routes are defined in `server/api.py`. Query parameter defaults: `source="kite"`, `slab=30`, `profile="Balanced"`.

| Method | Path | Parameters / body | Response | Handler -> main calls |
|---|---|---|---|---|
| GET | `/api/meta` | - | `llm_configured, model, profiles, slabs, sources` | `meta` |
| POST | `/api/refresh` | - | `{ok: true}` | `clear_all_caches` |
| GET | `/api/symbols` | `source` | held symbols first, then every NSE listing `{symbol, name, held}` | `_listed` (6 h) |
| GET | `/api/portfolio` | `source` | `broker, totals, glance, rows[], chart[]` | `core.portfolio`, `cached_opinion`, `final_call` |
| POST | `/api/ai-opinion/{symbol}` | `source, slab` | `{opinion, error, final}` | `core.ai_opinion` |
| GET | `/api/stock/{symbol}` | `source` | verdict and pillars, sentiment, opinion, final, price with MA50/MA200, key numbers, yearly/quarterly results with links, Yahoo-vs-NSE crosscheck, filings, links, about | `core.get_analysis`, `load_financials`, `crosscheck` |
| GET | `/api/peers/{symbol}` | `horizon, slab, web, source` | header, discovery log, scorecard, map, grid, ratios, ranks, best peers, AI verdict if cached | `core.peer_run`, `peer_analysis.*` |
| GET | `/api/peers/{symbol}/performance` | `period (1Y/3Y/5Y), compare (csv), slab, web` | rebased series incl. NIFTY 50 | `core.peer_run` |
| POST | `/api/peers/{symbol}/ai` | `horizon, slab, web` | peer verdict with cites, check | `peer_ai.analyse` |
| POST | `/api/peers/{symbol}/rerun` | - | `{ok: true}` | deletes `data/cache/peers/{symbol}.json` |
| GET | `/api/peers/{symbol}/news` | `horizon, slab, web` | target + 3 best peers: headlines with FinBERT labels | `_scored_news` |
| GET | `/api/screener/meta` | - | industries, scopes, column metadata | `index_universe` |
| POST | `/api/screener/translate` | `{query}` | validated spec + model | `screener.nl_to_spec` |
| POST | `/api/screener/run` | `{scope, industries, filters, sort_by, ascending, limit, confirm}` | rows or `needs_confirm` with ETA (pool > 150) | `_screen_data`, `screener.apply` |
| GET | `/api/screener/table` | `scope, refresh` | `status, done, total, phase, error` (+ `rows, built_at` when ready) | background `_build_table` |
| GET | `/api/strategies` | `source, slab, profile` | rows, recommended with reasons, curves, test days | `core.strategy_set`, `strategies.recommend` |
| GET | `/api/bonds` | `source, slab` | every tax-free bond with status, best bond, ranges, sources, rules | `core.bonds_all`, `core.bonds` |
| GET | `/api/sentiment` | `source` | sentiment per holding | `core.portfolio` |
| GET | `/api/sentiment/{symbol}` | `source` | per-source scores and weights, every evidence item | `core.get_analysis` |
| POST | `/api/chat` | query `source, slab, profile`; body `{question, history[], focus}` | `text/plain` stream; then `\x1e` + fact-check JSON | `chatbot.stream_answer`, `grounding.verify` |
| GET | `/api/chat/meta` | `source` | `configured, model, symbols` | - |
| GET | `/api/kite/login` | - | 307 redirect to Zerodha login | `KiteBroker.login_url` |
| GET | `/callback` | `request_token, status` | saves token to `.env`, clears caches, redirects to `/?kite=connected` | `KiteBroker.exchange_request_token` |
| GET | `/assets/*`, `/{path}` | - | built SPA files / `index.html` | `StaticFiles`, `spa` |

Error responses use FastAPI's `{"detail": "..."}`; status codes: 400 (empty question, unknown scope, failed Kite
login), 404 (symbol not found), 409 (account has no holdings), 422 (not enough price history for peers), 500
(`KITE_API_KEY` missing), 503 (portfolio, market data or LLM unavailable).

### 9.2 External services

| Provider | Purpose | Called from | Request / response | Authentication | Failure handling |
|---|---|---|---|---|---|
| NSE archives (`nsearchives.nseindia.com`) | Daily CM bhavcopy ZIP, `DEBT.csv`, index constituent CSVs, `EQUITY_L.csv` | `nse_archive.bhavcopy`, `debt_master`, `universe._fetch_csv`, `live_check` | HTTPS GET, CSV/ZIP | None (browser-like User-Agent) | Return empty / last cached copy; `.none` marker for missing days |
| NSE web APIs (`www.nseindia.com/api`) | Live bond quotes, integrated filings index, corporate announcements | `nse_archive.live_bonds`, `filings_index`, `nse.announcements` | HTTPS GET, JSON | None | Return empty; UI links to the NSE page |
| NSE XBRL documents | Company result filings | `filings.results` via `nse_archive.fetch_text` | XML | None | Skip period on fetch/parse failure |
| Yahoo Finance (`yfinance`) | Prices, fundamentals, FX, financial statements, analyst targets | `data/market.py`, `broker/mock_zerodha.live_quotes` | Python library | None | Empty frames/dicts; sequential retry for rate-limited symbols; offline snapshot for mock prices |
| Google News RSS | Headlines | `data/news.headlines` | RSS XML | None | `[]` with a warning log |
| Groq API | `chat.completions` (JSON mode, streaming, `browser_search` tool) | `llm.py`, `chatbot.py` | Messages in, JSON/text out | `GROQ_API_KEY` (env) | Model fallback; SDK retries honour `retry-after`; `LLMError` with readable message; chat falls back to rule answers |
| Hugging Face Hub | Download `ProsusAI/finbert` (or `SENTIMENT_MODEL`) | `sentiment._finbert` | Model weights | None | VADER fallback |
| Zerodha Kite Connect | Login URL, token exchange, profile, holdings | `broker/kite.py`, `/callback`, `scripts/kite_login.py` | `kiteconnect` SDK | API key + secret + daily access token | `KiteNotConnected` -> 503 with login hint |
| Angel One SmartAPI | Login (PIN + TOTP), holdings | `broker/angel.py` | `SmartApi` SDK | API key, client code, PIN, TOTP secret | `AngelNotConnected`; read-only proxy |

---

## 10. Data storage architecture

**Database technology: Not identified in the current implementation.** No SQL/NoSQL database or ORM is used.
Persistence consists of files and in-process memory.

### 10.1 Disk cache (`data/cache/`, git-ignored)

| Path | Content | Written by | Lifetime |
|---|---|---|---|
| `equity_list.csv`, `nifty500.csv`, `total_market.csv`, `microcap250.csv` | NSE lists | `universe._fetch_csv` | Refreshed after 24 h; last copy used if NSE is down |
| `info_v2/{SYMBOL}.json` | Currency-normalised Yahoo info | `market.get_info_cached` | 12 h; empty responses not cached |
| `info/` | Older, pre-normalisation info files | Not written by the current code | Legacy |
| `nse/bhav/{YYYYMMDD}_{N or ALL}.csv` (+ `.none`) | Bond rows of each day's bhavcopy | `nse_archive.bhavcopy` | Forever (past days never change); `.none` retried within 3 days |
| `nse/DEBT.csv` | Debt security master | `nse_archive.debt_master` | 24 h |
| `nse/live_bonds.json` | Live bond quotes | `nse_archive.live_bonds` | 10 min |
| `nse/filings/{SYMBOL}.json` | Integrated-filing index | `nse_archive.filings_index` | 6 h |
| `nse/docs/*` | XBRL documents | `nse_archive.fetch_text` | Forever (revisions get new URLs) |
| `peers/{SYMBOL}.json` | LLM peer-search result | `peer_discovery._ask_llm` | 7 days (1 day for fallback results) |

### 10.2 In-memory state

TTL caches (see [Section 5.2](#52-orchestration---servercorepy)) plus `AI_OPS`, `PEER_FACTS`, `PEER_AI`
(`server/core.py`), `_TABLES` (`server/api.py`), `_FX` (`data/market.py`) and the FinBERT pipeline
(`lru_cache`). All are lost on restart; `POST /api/refresh` clears the TTL caches only.

### 10.3 Logical data model

There are no tables or foreign keys; the diagram below shows how the main in-memory entities relate.

```mermaid
erDiagram
    BROKER ||--o{ HOLDING : returns
    HOLDING ||--|| ANALYSIS : "analysed as"
    ANALYSIS ||--|{ EVIDENCE_ITEM : collects
    ANALYSIS ||--|| SENTIMENT : fuses
    ANALYSIS ||--|| VERDICT : "scorecard 1"
    VERDICT ||--|{ PILLAR : has
    ANALYSIS ||--o| AI_OPINION : "analyst 2"
    AI_OPINION }o--|{ EVIDENCE_ITEM : cites
    ANALYSIS ||--|| FINAL_DECISION : combine
    ANALYSIS ||--|| PEER_TABLE : compares
    PEER_TABLE }o--o{ TAX_FREE_BOND : includes
    PORTFOLIO ||--|{ STRATEGY : evaluates
    STRATEGY }o--o{ TAX_FREE_BOND : allocates

    HOLDING {
        string tradingsymbol
        string exchange
        int quantity
        float average_price
        float last_price
        float close_price
    }
    EVIDENCE_ITEM {
        string source
        string text
        string method
        float score
        string label
    }
    VERDICT {
        string action
        float score
        string confidence
        string summary
    }
    AI_OPINION {
        string action
        string confidence
        string summary
        int dropped_uncited
        int citations_corrected
    }
    FINAL_DECISION {
        string action
        string agreement
        string note
    }
    TAX_FREE_BOND {
        string symbol
        string series
        float coupon_pct
        date maturity
        float price
        float ytm_pct
        string status
    }
    STRATEGY {
        string key
        float vol_pct
        float test_return_pct
        float income_per_year
    }
```

**CRUD.** Create/update: cache files and dictionaries are written as results are computed; the Kite callback
updates `KITE_ACCESS_TOKEN` in `.env`. Delete: `/api/peers/{symbol}/rerun` removes one peer cache file;
`/api/refresh` clears memory caches. Nothing is ever written to a broker account.

---

## 11. Configuration and environment

Configuration is loaded from `.env` at the project root by `server/core.py` (`load_dotenv`), and by
`scripts/kite_login.py`. Values are read with `os.getenv` when needed. **Secret values are never shown here.**

| Variable | Purpose | Read in | Required |
|---|---|---|---|
| `GROQ_API_KEY` | Groq API key for every LLM feature | `llm.is_configured`, `chatbot.is_configured`, Groq SDK | For AI features (app runs without it) |
| `GROQ_MODEL` | Preferred model, tried before the defaults | `llm.MODELS` | No |
| `GROQ_SEARCH_MODEL` | Preferred web-search model | `llm.SEARCH_MODELS` | No (not in `.env.example`) |
| `GROQ_REASONING_EFFORT` | `reasoning_effort` for JSON and chat calls (default `medium`) | `llm.reasoning_effort` | No (not in `.env.example`) |
| `SENTIMENT_MODEL` | Hugging Face model id (default `ProsusAI/finbert`) | `analysis/sentiment.py` | No |
| `KITE_API_KEY`, `KITE_API_SECRET` | Kite Connect app credentials | `broker/kite.py`, `/api/kite/login`, `/callback` | For `source=kite` |
| `KITE_ACCESS_TOKEN` | Daily access token, written by `/callback` or `kite_login.py` | `broker/kite.py` | For `source=kite` |
| `ANGEL_API_KEY`, `ANGEL_CLIENT_CODE`, `ANGEL_PIN`, `ANGEL_TOTP_SECRET` | Angel One SmartAPI login | `broker/angel.py` | For `source=angel` (not in `.env.example`) |
| `API_PORT` | Backend port for the Vite dev proxy (default 8000) | `web/vite.config.ts` | No |
| `KMP_DUPLICATE_LIB_OK` | Set to `TRUE` by `server/__init__.py` to avoid an OpenMP abort on Windows | process env | Automatic |

**Runtime settings in code:** cache TTLs ([Section 10](#10-data-storage-architecture)), bond rules
(`BOND_YIELD_MOVE_PP = 0.75`, `EX_DATE_GUARD_DAYS = 12`, `MAX_PRICE_AGE_DAYS = 21`, `MIN_DAYS_TRADED = 3`),
scorecard weights and thresholds, sentiment source weights, strategy profiles, peer grid thresholds,
`metrics.RISK_FREE_PCT = 6.5`.

**User settings** (browser `localStorage`): broker source, tax slab, risk profile, theme; sent as query parameters.

**Development vs production.** There is no separate configuration. Development runs Vite on 5173 with a proxy to
the API; "production" is the same FastAPI process serving `web/dist`.

**Secrets management.** Plain `.env` file, excluded by `.gitignore`. The Kite token is rewritten into `.env` daily.

---

## 12. Execution and deployment

Commands below come from `README.md`, `web/package.json`, `server/api.py` and the scripts' docstrings.

```bash
# 1. Python dependencies
pip install -r requirements.txt
#    optional live brokers
pip install kiteconnect                    # Zerodha
pip install smartapi-python pyotp          # Angel One (named in broker/angel.py's error message)

# 2. Configuration
cp .env.example .env                       # then fill in GROQ_API_KEY (and broker keys if used)

# 3. Frontend build (served by FastAPI from web/dist)
cd web && npm install && npm run build && cd ..   # build = tsc -b && vite build

# 4. Run
uvicorn server.api:app --port 8000         # open http://localhost:8000

# Frontend development with hot reload (API must be running)
cd web && npm run dev                      # http://localhost:5173, proxies /api to 127.0.0.1:${API_PORT:-8000}

# Daily Zerodha login (alternative to the browser flow at /api/kite/login)
python scripts/kite_login.py               # or: python scripts/kite_login.py --check

# Tests
python -m pytest -q                        # offline unit tests (21 passed, ~80 s incl. FinBERT load)
python scripts/live_check.py               # against the running app; add --no-llm, --base URL
```

**Start-up costs.** The first run downloads FinBERT (about 440 MB); the first bond load downloads about 13 months of
NSE bhavcopies (bond rows cached). The README reports a full load of about 30 seconds afterwards.

**Containers / deployment / infrastructure:** Not identified in the current implementation (no Dockerfile,
CI configuration or deployment manifest). The app needs outbound internet access to NSE, Yahoo, Google News, Groq,
Hugging Face and the chosen broker. The Kite redirect URL is configured as `http://127.0.0.1:8000/callback`
(`broker/kite.py` docstring), which ties live Zerodha login to that host and port.

---

## 13. Error handling, logging and monitoring

- **Data layer never raises on network errors.** `market`, `nse_archive`, `nse`, `news`, `universe` catch
  exceptions, log them (`logging.getLogger(__name__)`, `info`/`warning`) and return empty data or the last cached
  copy. Callers treat empty data as "no evidence" and renormalise weights.
- **Domain exceptions -> HTTP.** `core.NoHoldings` -> 409; any other portfolio failure -> 503 with the original
  message; unknown symbols -> 404; insufficient history -> 422; `llm.LLMError` -> 503 for peer AI and screener
  translation, or an `error` field for the AI analyst (`core.ai_opinion` never raises).
- **LLM retries.** Groq SDK `max_retries` (3 for JSON, 2 for search and chat) waits per `retry-after` on 429; the
  code additionally walks the model list twice (`complete_json`) or gives each search model two attempts with a
  2-second pause (`search_json`). Chat never splices two models' partial answers: if a stream breaks after output,
  it asks the user to retry.
- **Validation failures.** Invalid LLM actions raise `LLMError`; uncited or ungrounded points are dropped and
  counted (`dropped_uncited`, `citations_corrected`); screener specs are filtered to known fields and operators;
  malformed filters are skipped in `apply`; invalid symbols are dropped with a reason shown in the discovery log.
- **Bond engine refuses rather than guesses.** Each non-computable bond carries a human-readable `status`.
- **Frontend.** `ApiError` shows FastAPI's `detail`; the ticker shows a "Connect Zerodha" button on login errors.
- **Monitoring and observability:** Not identified in the current implementation beyond Python `logging` (no log
  configuration, metrics, tracing or health endpoint). Uvicorn's access log is the only request log.
  `scripts/live_check.py` acts as an on-demand correctness monitor.

---

## 14. Security architecture

| Area | Current implementation |
|---|---|
| Authentication | **None for the API.** Anyone who can reach the port can call every endpoint. Uvicorn binds to `127.0.0.1` by default, which limits exposure to the local machine unless started with `--host 0.0.0.0`. |
| Authorisation | Not identified (single-user design). |
| Broker credentials | Kept in `.env`; Kite token refreshed daily and written to `.env` by `/callback`. Angel One access is restricted to read calls by the `ReadOnlyAngel` allowlist proxy, so the app cannot place orders. Kite access uses only `holdings()` and `profile()`. |
| LLM output safety | Evidence-only prompts, mandatory citations, per-point numeric re-citation, whole-text numeric fact-check, dual-key decision, ticker validation against NSE listings, removal of web citation markers. |
| Input validation | Symbols normalised (`universe.normalize`) and unknown ones return 404; screener fields/operators allow-listed; `profile` falls back to "Balanced"; screener `scope` validated. `slab` is not range-checked server-side. |
| Data protection | No personal data beyond broker holdings, which stay in memory. `.env` and `data/cache/` are git-ignored. |
| Transport | HTTP on localhost; TLS Not identified in the current implementation. |

**Security-sensitive areas (verified):**

1. **Path traversal in the SPA fallback route.** `spa()` in `server/api.py` returns `DIST / path` whenever that
   path is a file, without checking that it stays inside `web/dist`. A minimal replica of the same route under
   FastAPI's `TestClient` served a file outside the directory for `GET /..%2F..%2F.env` and
   `GET /%2e%2e/%2e%2e/.env`. In this project that resolves to `btp/.env`, which holds the Groq, Kite and Angel One
   credentials. Fix: resolve the path and verify it is inside `DIST` (for example
   `f.resolve().is_relative_to(DIST.resolve())`) before serving it.
2. **`/callback` accepts any `request_token`** and writes the resulting access token into `.env`; there is no
   `state` parameter check. Combined with the absence of API authentication, this endpoint should not be exposed
   beyond localhost.
3. **CORS** is not configured (same-origin only), which is appropriate for the bundled SPA.

---

## 15. Design decisions and patterns

| Pattern | Where | Why (from the code and its comments) |
|---|---|---|
| Layered architecture | data -> analysis -> server -> web | Every number a decision depends on is computed deterministically and can be audited; LLMs are confined to one layer. |
| Adapter + Factory | `broker/base.py`, `broker/__init__.get_broker` | Simulated, Kite and Angel brokers return identical `Holding` objects; "nothing else changes" when switching. |
| Proxy (allowlist) | `broker/angel.ReadOnlyAngel` | Angel One has no read-only key type, so read-only access is enforced in code. |
| Decorator-based memoisation | `server/util.ttl_cache`, `functools.lru_cache` | Expensive downloads and model loads; per-key locks prevent duplicate work under concurrent requests. |
| Gateway / Facade | `llm.py`, `server/core.py` | One place for model choice, retries and error translation; one orchestration entry for the API. |
| Strategy objects | `analysis/strategies.Strategy` | Each portfolio strategy is data (allocations) evaluated by the same `_evaluate`. |
| Guard / validator pipeline | `ai_analyst._clean_points`, `grounding.recite/verify`, `screener.nl_to_spec`, `peer_discovery.resolve_symbol` | LLM output is treated as untrusted input. |
| Dual-key decision | `ai_analyst.combine` | No model acts alone; disagreement becomes HOLD with the reason shown. |
| Background job with polling | `/api/screener/table` | Building a 750-stock table takes minutes; the UI shows progress instead of timing out. |
| Graceful degradation | data layer, sentiment fallback, chat `fallback_answer` | The app keeps working offline or without keys. |
| Singleton-like module state | `server/core` dictionaries, `_FX`, FinBERT pipeline | Single-user process; documented as "what Streamlit kept in session_state". |

Not used: microservices, dependency injection framework, repository pattern, ORM, event bus.

---

## 16. Codebase execution map

**Process start**

```
uvicorn server.api:app
└─ server/__init__.py            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
└─ server/api.py
   ├─ from . import core          -> sys.path += ROOT; load_dotenv(.env); import llm, analysis.*, broker, data.*
   ├─ import chatbot, llm, analysis.*, data.*
   ├─ app = FastAPI(...); routes registered
   ├─ if web/dist exists: mount /assets, register spa()
   └─ startup: _warm() -> Thread(core.warm_sentiment) -> sentiment.engine_name() -> _finbert() [HF download/load]
```

**`GET /api/portfolio`**

```
api.portfolio(source)
└─ api._portfolio -> core.portfolio(source)                     [ttl 1800]
   ├─ core.load_holdings -> broker.get_broker(source).holdings()  [Kite/Angel API, Yahoo via live_quotes]
   ├─ data.peers.peers_for(symbol)                                 universe = holdings + curated peers
   ├─ core.load_universe -> market.get_history(+^NSEI, "1y"), market.get_infos   [Yahoo]
   ├─ core.load_news -> news.headlines                             [Google News RSS]
   ├─ core.load_company_data -> load_financials -> filings.results -> nse_archive.filings_index, fetch_text [NSE]
   │                                                  (fallback market.get_quarterly / get_financials [Yahoo])
   │                         -> nse.announcements                  [NSE API]
   └─ core.analyze (per holding)
      ├─ peer_compare.build_table, peer_medians, metrics.risk_return
      ├─ evidence.collect
      ├─ core._sentiment -> sentiment.analyze_all -> score_texts (FinBERT)
      └─ recommendation.evaluate
└─ per row: core.cached_opinion, core.final_call -> ai_analyst.combine
└─ J(...) -> util.clean -> JSONResponse
```

**`POST /api/ai-opinion/{symbol}`**

```
api.ai_opinion -> universe.normalize -> core.get_analysis
└─ core.ai_opinion
   ├─ core.comparison_for -> core.bonds -> bonds_data.load -> load_all [NSE bhavcopy, DEBT.csv, live bonds]
   │                      -> peer_compare.build_table/bucketize/comparison_lines
   └─ ai_analyst.second_opinion
      ├─ build_prompt
      ├─ llm.complete_json                                       [Groq]
      ├─ _clean_points -> grounding.recite -> grounding.verify
      └─ grounding.verify (whole text)
└─ core.final_call -> ai_analyst.combine
```

**`GET /api/peers/{symbol}`**

```
api.peers -> api._peer_core -> core.peer_run -> peer_pipeline.run
   ├─ market.get_info_cached                                    [Yahoo, disk 12 h]
   ├─ peer_discovery.candidates -> universe.*, _ask_llm -> llm.search_json / complete_json [Groq]
   ├─ market.get_history(5y)                                    [Yahoo]
   ├─ peer_discovery.verify_uncertain -> llm.complete_json       [Groq]
   ├─ peer_discovery.select_peers
   └─ peer_analysis.build (+ bonds)
└─ peer_analysis.classify, grid, explain, rank_table, fact_lines -> core.PEER_FACTS
```

**`POST /api/chat`**

```
api.chat -> _chat_context -> core.portfolio, core.bonds, core.strategy_set, strategies.recommend,
                             core.comparison_for, core.cached_opinion, core.final_call, core.PEER_FACTS
└─ StreamingResponse(gen)
   ├─ chatbot.stream_answer -> render_context -> groq.chat.completions(stream=True)   [Groq]
   └─ grounding.verify(answer, render_context + question) -> "\x1e" + check_text JSON
```

**Modules that trigger external calls:** `data/market.py`, `data/nse_archive.py`, `data/nse.py`, `data/news.py`,
`data/universe.py`, `broker/*`, `llm.py`, `chatbot.py`, `analysis/sentiment.py` (model download),
`scripts/live_check.py`. **Database operations:** none (file writes in `data/*` caches and `.env` in `/callback`).
**Final output generation:** `server/api.py` handlers -> `util.clean` -> JSON; `web/src/pages/*` render it.

---

## 17. Dependencies and coupling

```mermaid
flowchart LR
    api["server/api.py"] --> core["server/core.py"]
    api --> util["server/util.py"]
    core --> util
    api --> chatbot["chatbot.py"]
    chatbot --> llm["llm.py"]
    core --> llm
    core --> broker["broker"]
    core --> analysis["analysis/*"]
    core --> data["data/*"]
    api --> analysis
    api --> data
    analysis --> data
    analysis --> llm
    broker --> mock["broker/mock_zerodha.live_quotes"]
    data --> cache[("data/cache")]
    scripts["scripts/live_check.py"] -->|"HTTP"| api
    scripts --> grounding["analysis/grounding.py"]
```

- **Critical dependencies.** Yahoo Finance (prices for every broker, fundamentals): if it is unreachable,
  `core.portfolio` fails with 503. NSE availability drives results, filings and bonds but degrades gracefully.
  Groq is optional. FinBERT is optional (VADER fallback).
- **Shared utilities.** `analysis/metrics.py` (used by peers, strategies, scorecard), `analysis/grounding.py`
  (AI analyst, peer AI, chat, live check), `server/util.py` (caching and JSON), `broker/mock_zerodha.live_quotes`
  (all brokers' prices), `data/universe.normalize` (every symbol route).
- **Single points of failure.** The single API process (all state in memory); Yahoo Finance; the `.env` file.
- **Tight coupling.** `server/api.py` reaches into DataFrame column names produced by `peer_analysis`
  (`kind`, `peer_score`, `score_*`) and into `core` dictionaries (`PEER_FACTS`, `PEER_AI`). `broker/kite.py` and
  `broker/angel.py` import `live_quotes` from the mock broker. `strategies.build` expects bond columns from
  `bonds.load`. `chatbot.render_context` expects the exact keys built by `api._chat_context`.
- **Loose coupling.** Brokers (shared `Holding` contract), data-layer functions (plain DataFrames/dicts), the
  LLM gateway (callers only see `complete_json`/`search_json`/`LLMError`), and the frontend (JSON contract).

---

## 18. Limitations and improvements

### 18.1 Verified problems (observed in code or by running it)

| # | Finding | Evidence |
|---|---|---|
| 1 | Path traversal in `spa()` can serve `.env` | Reproduced with a replica of the route ([Section 14](#14-security-architecture)) |
| 2 | No API authentication; `/callback` writes tokens without a `state` check | `server/api.py` |
| 3 | `README.md` is out of date: it says holdings are simulated by default and real Zerodha is "later", but the server and UI default to `source="kite"`, Kite is implemented, and Angel One is supported but not mentioned | `server/api.py` defaults, `web/src/settings.tsx`, `broker/` |
| 4 | `.env.example` lacks `ANGEL_*`, `GROQ_SEARCH_MODEL`, `GROQ_REASONING_EFFORT`; `requirements.txt` lacks `smartapi-python` and `pyotp` | Files compared with `os.getenv` calls and imports |
| 5 | Stale references to a removed Streamlit app: `server/core.py` ("the non-UI half of app.py"), `server/util.py` ("mirrors app.py"), `chatbot.py` ("Space's secrets on Hugging Face"), `.gitignore` (`.streamlit/secrets.toml`) | No `app.py` exists |
| 6 | Unused code: `peer_compare.switch_outcome`, `grounding.badge`, `market.get_ohlc`, `Broker.is_simulated`, `universe.industries`; `sentiment.analyze` is only used by tests; `data/cache/info/` is superseded by `info_v2/` | Repository-wide search |
| 7 | All per-user state (`AI_OPS`, `PEER_FACTS`, `PEER_AI`, `_TABLES`) is global to the process, so two users or browser profiles share it, and it is lost on restart | `server/core.py`, `server/api.py` |
| 8 | Thesis build depends on `thesis/source/img/`, which is not in the repository | `thesis/source/build.js` (`IMG = path.join(__dirname, "img")`) |
| 9 | `@app.on_event("startup")` is FastAPI's deprecated start-up hook (lifespan handlers are the replacement) | `server/api.py` |

### 18.2 Potential improvements (not bugs)

- **Security:** fix the SPA path check; add a local token or bind-address check for state-changing routes
  (`/api/refresh`, `/callback`, `/rerun`); validate `slab` against `SLABS`.
- **Scalability:** move per-user state into a keyed store (session or user ID) and caches into a shared cache if
  more than one user or process is needed; the screener build makes one Yahoo info call per stock, so a bulk
  fundamentals source would cut minutes from cold starts.
- **Reliability:** Yahoo is a single point of failure for prices; NSE bhavcopy closes (already downloaded for bonds)
  could serve as a price fallback. Add a health endpoint and structured logging configuration.
- **Maintainability:** split `server/api.py` (785 lines, response shaping mixed with routing) into routers and
  presenters; replace dictionary contracts between `api._chat_context` and `chatbot.render_context` with typed
  models; remove the dead code listed above.
- **Testing:** add API-level tests with FastAPI's `TestClient` (including the SPA path check) alongside the
  existing offline unit tests and the live checker.
- **Configuration:** pin Python dependency versions (only lower bounds are given) for reproducible installs.

---

*Prepared from a full read of `server/`, `analysis/`, `data/`, `broker/`, `llm.py`, `chatbot.py`, `scripts/`,
`tests/`, `web/src/` and configuration files. Test status: `python -m pytest -q` -> 21 passed (11 November 2026).*
