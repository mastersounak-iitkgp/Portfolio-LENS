# Portfolio Lens

A Bloomberg-style dashboard for people who aren't finance professionals. It reads
your Zerodha holdings (simulated for now) and compares each stock with **similar
companies and tax-free bonds**. It also tests **investment strategies** for the
whole portfolio and gives a Buy / Hold / Sell decision. **Every decision states its
reasons**, and every number the AI writes is fact-checked against the data.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env                    # put your GROQ_API_KEY in .env (never commit it)
cd web && npm install && npm run build && cd ..
uvicorn server.api:app --port 8000      # open http://localhost:8000
```

The app is a React + TypeScript frontend (`web/`, Vite + Recharts) served by a FastAPI layer
(`server/`) over the Python analysis modules. For frontend work with hot reload, keep the API
running and start `cd web && npm run dev` (http://localhost:5173, proxies `/api` to port 8000;
set `API_PORT` if the API runs elsewhere). Tax slab, risk appetite, broker and theme are under
**Settings**; **Refresh** clears every cache.

The first run downloads FinBERT (about 440 MB) from Hugging Face, and the first bond load
downloads about 13 months of NSE bhavcopies (bond rows only, cached on disk). After that a full
load takes about 30 seconds and results are cached for 30 minutes.

### Checking it end to end

```bash
python -m pytest -q                     # offline unit tests
python scripts/live_check.py            # against the running app (add --no-llm to skip Groq)
```

`live_check.py` trusts nothing the app says: it compares prices with NSE's official bhavcopy,
bond inputs with NSE's debt master, recomputes every bond yield with an independent solver,
recomputes scorecards, sentiment fusion, peer-grid placement and medians, checks every AI point
against the evidence it cites, and probes edge cases (unknown symbols, `M&M`, `BAJAJ-AUTO`,
missing broker credentials, bogus screener fields, chat questions the data can't answer).

## Tabs

| Tab | What it does |
|---|---|
| Overview | Portfolio value and P&L, plus each holding's all-data sentiment (three FinBERT specialists, shown per source on the Stock page), scorecard, AI analyst view and **final decision** |
| **Peer analysis** | Works for **any NSE stock**, not just holdings. It finds peers from NSE's industry list, Yahoo's industry, an **AI with live web search** (Groq gpt-oss + browser_search) and the curated list. Every AI suggestion is validated against NSE's listing file and real price history, and cross-sector suggestions are checked against business descriptions. Stocks, **debt ETFs** and **tax-free bonds** all go on one risk-return map, sorted into a **3 × 3 grid** (lower / similar / higher risk × higher / similar / lower return, top 4 each, with computed reasons). It also covers 1M-5Y returns, volatility, drawdown, beta, Sharpe/Sortino/Calmar, ~25 ratios (valuation, profitability, growth, health, ownership) with percentile ranks, an AI peer verdict that is fact-checked, and news with FinBERT sentiment for the stock and its peers. |
| **Screener** | Screens NIFTY 500 / Total Market / Microcap on the same metrics. You can type a request in plain English: the AI turns it into filters (shown to you), and code applies them to live data. |
| **Strategies** | Compares 6 ways to hold the same money: keep as is, upgrade to best peers, half in bonds, mostly bonds, sector leaders, and exit SELL-rated stocks. Each is measured on risk, locked-in tax-free bond return, and an **honest out-of-sample test**. It then recommends one for your risk profile and lists the reasons. |
| Tax-free bonds | Every bond whose official NSE name says tax-free, priced live from NSE, with yield to maturity calculated (or the reason it can't be) and every source linked |
| Stock | The final decision, with scorecard pillars, a cited AI analyst opinion, a fact-check, the price chart, key ratios, results from the company's NSE filings (each linked) with a Yahoo cross-check, and NSE announcements |
| Ask AI | A chat assistant (Groq LLM) grounded in the dashboard data. Every answer is fact-checked. |

## How a Buy / Hold / Sell decision is made

1. **Gather evidence from every source.** That means news (30 days), official NSE
   filings, quarterly and yearly results, price action vs NIFTY 50, and analyst
   targets and ratings. Numbers are turned into factual sentences, such as
   "Quarterly net profit fell 45% year-on-year."
2. **FinBERT** (Hugging Face `ProsusAI/finbert`, a finance language model) scores
   every item from −1 to +1. The scores are fused per source with these weights:
   news 35%, results 25%, price 15%, analysts 15%, filings 10%.
3. **Scorecard ①** (`analysis/recommendation.py`) produces a 0–100 score:
   - FinBERT all-data sentiment: 40%
   - Valuation vs peers: 15%
   - Business health: 20%
   - Trend: 10%
   - Risk: 15%

   A score of 62 or more is BUY, below 45 is SELL, and anything in between is HOLD.
   Each pillar lists its reasons.
4. **AI analyst ②** (Groq `openai/gpt-oss-120b`) reads the same numbered evidence
   and the peer/bond comparison, then makes its own call. **Every point it makes must
   cite evidence IDs.**
5. **Final decision (AI-led blend).** The AI analyst leads, because it reasons over all the evidence
   and the peer/bond comparison, while the scorecard is narrower (FinBERT-family sentiment + fixed rules).
   The AI's call and confidence become a score (BUY 85/75/65, HOLD 50, SELL 35/25/15 for low/medium/high),
   weighted 65% / 60% / 50% for high / medium / low confidence and scaled down if its numbers fail the
   fact-check; the scorecard score gets the rest. 60+ is BUY, 40 or less is SELL. Guardrail: the AI alone
   can never turn a scorecard BUY into SELL or a scorecard SELL into BUY (that case is HOLD).

## Anti-hallucination measures

| Risk | Guard |
|---|---|
| AI invents numbers | `analysis/grounding.py` extracts every number from AI text and checks it against the data the AI was given. A match must have the same unit (%, ₹, ×) and be within rounding, and lakh/crore conversions are handled. The UI shows the result and lists any number that couldn't be verified. |
| AI invents reasons | AI points must cite evidence IDs (E1, E2… / F1, F2…). Points citing nothing or a non-existent ID are **dropped**. Every number in a point must be in the evidence *that point* cites: if it sits in a different line the citation is corrected (and counted); if it is in no evidence at all the point is dropped. You can open the cited evidence. |
| AI guesses company names | Real company names are included in the data, and the AI is told never to expand a ticker on its own. (This was added after testing caught the chat calling RVNL "Rashtriya Videsh Nivesh"; it is Rail Vikas Nigam.) |
| AI decides alone | The AI leads the blend, but cannot overturn a firm scorecard verdict to the opposite side. |
| Comparisons and strategies | 100% computed by code. No LLM writes those reasons. |
| Hindsight in strategy tests | Stock picks use only data from before the test window. Results are measured on the last 6 months, which the picks never saw. "Past year" is shown separately and labelled *hindsight*. |
| One-off profits | When exceptional items are at least 25% of a quarter's profit, the evidence says so with the pre-exceptional result (e.g. Vodafone Idea's Mar-2026 profit of ₹51,970 cr includes a ₹57,491 cr exceptional gain), so neither FinBERT nor the AI reads a one-time gain as an improvement. |
| Wrong currency | Yahoo reports some companies (e.g. Infosys) in USD while prices are in INR, which made Yahoo's own P/S 229 and EV/EBITDA 968 for Infosys. Amounts are converted at Yahoo's live FX rate and the ratios recomputed; with no FX rate they are left blank. |
| FinBERT misreads | Tested: it is reliable on *changes* (rose/fell, above/below trend) but wrong on *levels* ("P/E 11.7 vs 15" scored negative). So levels are judged by rules, not FinBERT. It also misreads some Indian slang ("bags order"). Every label is shown with its confidence. |

## Data sources (nothing made up)

| Data | Source |
|---|---|
| Holdings | `broker/mock_zerodha.py`: 8 real NSE stocks with made-up quantities and buy prices, and **live** prices |
| Prices, ratios, analyst targets | Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance) (NSE-listed data); checked against NSE's official bhavcopy close by `live_check.py` |
| Quarterly and yearly results | **The company's own filing with NSE** (SEBI Integrated Filing, XBRL) from `nseindia.com/api/integrated-filing-results`; every period links to its filing. Consolidated if filed, else standalone, never mixed. Yahoo is used only where NSE has no filing (annual history before 2025) and is labelled. |
| Company announcements | NSE corporate announcements API |
| News | Google News RSS (each headline links to the article) |
| Peers | NSE industry classification (NSE index files), Yahoo industry, AI web search, curated list; every symbol validated against NSE's `EQUITY_L.csv` |
| Tax-free bonds | **All from NSE.** Tax-free = the official instrument name in NSE's daily bhavcopy says "TAX FREE"/"TF" (issuer names are never used to guess). Coupon, face value, maturity: NSE debt master `DEBT.csv`. Price: NSE live bond quotes, or the latest bhavcopy close. Rating: only where NSE's feed states it. |

### How bond yields are calculated

NSE quotes these bonds including accrued interest: on the ex-interest date the price drops by
about one coupon (e.g. `876HUDCO28` fell from ₹1,144.02 to ₹1,051.37 on 1 Oct 2026 against an
₹87.60 coupon). The app finds that drop in 13 months of NSE closes to locate each bond's
interest date, then solves the yield to maturity from the last price. It refuses to show a
yield, and says why, when the drop can't be found, the next ex-date is under about two weeks
away, the price is over three weeks old, or the yield moves more than 0.5 pp if the interest
date shifts by ±45 days (typical near maturity). Duration and tax-equivalent yield are
calculated; price swing = duration × an **assumed** 0.75 pp yearly yield move (stated in the UI).

The previous hand-copied bond list (cleartax.in) was removed: it gave HUDCO 7.64% a maturity
of 2032-02-08, while NSE's master says 08-Feb-2031.

## AI models

| Job | Model | Runs on |
|---|---|---|
| Sentiment over all data | FinBERT `ProsusAI/finbert` | Locally via Hugging Face `transformers` (GPU if available) |
| AI analyst and chat | `openai/gpt-oss-120b`, with `gpt-oss-20b` as fallback | Groq API |

Groq's free tier limits each request to about 8,000 tokens per minute. Chat sends
full detail only for the stock you ask about, or the stock chosen under "Focus on".
**Get AI analyst opinion for all holdings** paces itself and retries on rate limits.

## Connecting real Zerodha later

The simulated and real brokers return identical `Holding` objects, so nothing else
changes.

1. Subscribe to Kite Connect at https://developers.kite.trade.
2. Run `pip install kiteconnect`.
3. Set `KITE_API_KEY`, `KITE_API_SECRET` and the daily `KITE_ACCESS_TOKEN` in `.env`.
   The login steps are in `broker/kite.py`.
4. Under **Settings**, choose **Zerodha Kite — live**.

## Project layout

```
server/                    FastAPI JSON API (api.py routes, core.py data loading and caching)
web/                       React frontend (src/pages: one file per page)
chatbot.py                 Groq chat, fed a compact fact sheet of the dashboard data
llm.py                     Shared Groq settings and the JSON helper
broker/                    base.py (Holding, Broker), mock_zerodha.py, kite.py
data/
  nse_archive.py           Official NSE files and APIs (bhavcopy, debt master, live bonds, filings)
  filings.py               Results read from the companies' NSE XBRL filings
  bonds.py                 Tax-free bonds: identification, ex-date detection, yield maths
  market.py                Yahoo Finance prices and fundamentals (currency-normalised)
  nse.py, news.py, peers.py, universe.py, fixed_income.py
analysis/
  evidence.py              Every data source turned into evidence statements
  sentiment.py             FinBERT scoring and per-source fusion
  recommendation.py        Scorecard ① with reasons
  ai_analyst.py            AI analyst ② (cited, per-point checked) and the final-decision rule
  peer_*.py                Peer discovery, full peer analysis, AI peer verdict
  strategies.py            Portfolio strategies and the out-of-sample test
  grounding.py             Numeric fact-checker and per-point citation check for all LLM output
  metrics.py               Return, volatility, drawdown, beta, Sharpe, RSI
scripts/live_check.py      End-to-end verification against NSE data
tests/                     python -m pytest -q   (offline unit tests)
```

## Ask AI: finance RAG agent (NSE and BSE)

The chat tab is a finance-specialist research agent (`rag/`), not a general chatbot.

* **Scope:** your Zerodha holdings and whole portfolio, any other company listed on NSE or BSE
  (4,999 companies joined by ISIN, including BSE-only ones, from `data/exchanges.py`), the market
  (NIFTY 50, SENSEX, sector indices, India VIX) and Indian-market concepts and tax rules.
* **Retrieval:** hybrid BM25 + finance embeddings (`FinLang/finance-embeddings-investopedia`), fused by
  reciprocal rank with metadata filters (stock, document type, recency). The index (`data/cache/rag/`)
  holds news, NSE and BSE filings, results, analyst views, StockTwits posts, company profiles and curated
  Indian-market reference notes (`rag/knowledge.py`). It fills itself as stocks are asked about.
* **Finance specialists:** each text type is scored by the model trained on it: ProsusAI/finbert (news,
  price action), yiyanghkust/finbert-tone (filings, results, analyst views), FinTwitBERT (retail posts).
* **Reasoning:** gpt-oss-120b on Groq with tool calling (`rag/tools.py`): stock snapshot with NSE and BSE
  prices, live news, results, comparison, indices, portfolio what-if, NSE/BSE lookup. Falls back to
  gpt-oss-20b and then Qwen when a model's free quota is used up.
* **Trust:** answers cite passages as [S1]…, and every number is fact-checked against the data the agent saw.
