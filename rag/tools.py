"""Deterministic finance tools the agent can call. The LLM never computes portfolio maths or
recalls market numbers from memory: every number it can use comes back from one of these.

Each tool returns a compact dict; `run()` serialises it and caps its size so a round of tool
calls stays inside the LLM provider's per-minute token budget.
"""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from data import bse, exchanges

from . import ingest
from .store import store

log = logging.getLogger(__name__)
MAX_CHARS = 2000


def _core():
    from server import core  # lazy: avoids an import cycle with the API module
    return core


def _r(x, d=2):
    try:
        if x is None or (isinstance(x, float) and x != x):
            return None
        return round(float(x), d)
    except (TypeError, ValueError):
        return None


def _cap(mcap) -> str | None:
    """Market cap as Indians write it: '₹55,530 crore' or '₹11.42 lakh crore'."""
    try:
        cr = float(mcap) / 1e7
    except (TypeError, ValueError):
        return None
    if not cr or cr != cr:
        return None
    return f"₹{cr / 1e5:.2f} lakh crore" if cr >= 1e5 else f"₹{cr:,.0f} crore"


def _resolve(symbol: str) -> dict | None:
    rec = exchanges.listing(symbol)
    if rec:
        return rec
    hits = exchanges.resolve(symbol, 1)
    return hits[0] if hits else None


# ------------------------------------------------------------------ tools
def find_stock(query: str) -> dict:
    hits = exchanges.resolve(query, 6)
    return {"matches": [{"symbol": h["symbol"], "name": h["name"], "listed_on": h["exchanges"],
                         "nse_symbol": h["nse_symbol"], "bse_code": h["bse_code"]} for h in hits]
            or "No NSE or BSE listed company matches that name."}


def get_stock(symbol: str, ctx: dict) -> dict:
    rec = _resolve(symbol)
    if not rec:
        return {"error": f"'{symbol}' is not an NSE or BSE listed company. Use find_stock with the company name."}
    sym = rec["symbol"]
    core = _core()
    a, held = core.get_analysis(sym, ctx["source"])
    bq = bse.quote(rec["bse_code"]) if rec.get("bse_code") else None
    out = {"symbol": sym, "name": rec["name"], "listed_on": rec["exchanges"], "nse_symbol": rec.get("nse_symbol"),
           "bse_code": rec.get("bse_code"), "isin": rec.get("isin")}
    if bq:
        out["bse_close"] = {"price": _r(bq["close"]), "change_pct": bq["change_pct"], "date": bq["trade_date"],
                            "group": bq["group"], "source": "BSE bhavcopy"}
    if a is None:
        out["note"] = "No price history or fundamentals available from market data for this stock."
        return out
    try:
        ingest.ingest_analysis(a)  # cache-miss fill: this stock's documents become searchable
    except Exception as exc:
        log.info("ingest failed for %s: %s", sym, exc)
    i, rr, v, s = a["info"], a["rr"], a["verdict"], a["sentiment"]
    out.update({
        "price": {"last": _r(rr.get("last") or i.get("currentPrice")), "exchange_feed": "NSE" if rec.get("nse_symbol") else "BSE",
                  "return_1y_pct": _r(rr.get("return_1y_pct"), 1), "volatility_pct": _r(rr.get("volatility_pct"), 1),
                  "max_drawdown_pct": _r(rr.get("max_drawdown_pct"), 1), "52w_high": _r(i.get("fiftyTwoWeekHigh")),
                  "52w_low": _r(i.get("fiftyTwoWeekLow"))},
        "fundamentals": {k: _r(i.get(f), 2) for k, f in [
            ("pe", "trailingPE"), ("pb", "priceToBook"), ("roe_pct", "returnOnEquity"), ("debt_to_equity", "debtToEquity"),
            ("profit_margin_pct", "profitMargins"), ("revenue_growth_pct", "revenueGrowth"),
            ("dividend_yield_pct", "dividendYield"), ("beta", "beta")]} | {
            "market_cap": _cap(i.get("marketCap")),
            "sector": i.get("sector"), "industry": i.get("industry"), "peer_group": a.get("group")},
        "analysts": {"target_mean": _r(i.get("targetMeanPrice")), "rating": i.get("recommendationKey"),
                     "n": i.get("numberOfAnalystOpinions")},
        "scorecard": {"action": v.action, "score": v.score, "summary": v.summary,
                      "reasons": [t for p in v.pillars.values() for _, t in p.reasons][:6]},
        "sentiment": {"overall": f"{s['label']} ({s['score']:+.2f})",
                      "by_source": {k: f"{x['label']} ({x['score']:+.2f}, {x['n_scored']} items)"
                                    for k, x in s["sources"].items() if x["score"] is not None},
                      "models": "news/price: ProsusAI/finbert; filings/results/analysts: finbert-tone; posts: FinTwitBERT"},
    })
    fin = core.final_call(a)
    op = core.cached_opinion(a)
    out["decision"] = {"final": fin["action"], "agreement": fin["agreement"],
                       "ai_analyst": f"{op['action']} ({op['confidence']}): {op['summary']}" if op else "not run yet"}
    if held:
        out["your_position"] = {"qty": held.get("quantity"), "avg_price": _r(held.get("average_price")),
                                "pnl_pct": _r(held.get("pnl_pct")), "value": _r(held.get("current_value"))}
    try:
        _, _, comp = core.comparison_for(a, ctx["slab"])
        out["alternatives"] = comp[:5]
    except Exception:
        pass
    return out


def search_documents(query: str, symbols: list[str] | None = None, doc_types: list[str] | None = None,
                     days: int | None = None) -> dict:
    syms = []
    for s in symbols or []:
        rec = _resolve(s)
        if rec:
            syms.append(rec["symbol"])
    hits = store().search(query, symbols=syms or None, doc_types=doc_types or None, days=days, k=7,
                          max_per_type=None if doc_types else 3)
    return {"passages": hits}


def get_live_news(query: str, symbol: str | None = None, days: int = 14) -> dict:
    sym = None
    if symbol:
        rec = _resolve(symbol)
        sym = rec["symbol"] if rec else None
        if rec and rec["name"].lower() not in query.lower():
            query = f'"{rec["name"].replace(" Limited", "").replace(" Ltd", "")}" {query}'.strip()
    docs = ingest.ingest_live_news(query, sym, days=days, limit=12)
    if not docs:
        return {"headlines": [], "note": "No recent news found for that search."}
    sc = [d["sentiment"]["score"] for d in docs]
    avg = sum(sc) / len(sc)
    return {"query": query, "model": "ProsusAI/finbert", "average_sentiment": round(avg, 2),
            "counts": {k: sum(1 for d in docs if d["sentiment"]["label"] == k) for k in ("Positive", "Neutral", "Negative")},
            "headlines": [{"title": d["text"], "outlet": d["source"], "date": (d["date"] or "")[:10],
                           "sentiment": d["sentiment"]["label"], "score": d["sentiment"]["score"], "link": d["link"]}
                          for d in docs[:10]]}


def _frame_rows(df: pd.DataFrame, n: int) -> list[dict]:
    if df is None or df.empty:
        return []
    rows = []
    for idx, r in df.tail(n).iterrows():
        # money written with its unit ("₹25,548 crore") so the fact-checker can match it unit-for-unit
        # frames are in ₹ crore; write money with its unit ("₹25,548 crore") so the fact-checker matches it unit-for-unit
        rows.append({"period": str(idx)[:10]} | {
            str(c): (f"₹{v:,.0f} crore" if isinstance(v, (int, float)) and v == v and "%" not in str(c)
                     and "margin" not in str(c).lower() and "eps" not in str(c).lower() else _r(v, 2))
            for c, v in r.items()})
    return rows


def get_financial_results(symbol: str) -> dict:
    rec = _resolve(symbol)
    if not rec:
        return {"error": "Unknown symbol."}
    y, q, _ = _core().load_financials(rec["symbol"])
    return {"symbol": rec["symbol"], "units": "₹ crore (money figures)",
            "quarterly_source": (q.attrs or {}).get("source", "NSE filings") if q is not None else None,
            "quarterly": _frame_rows(q, 5), "annual_source": (y.attrs or {}).get("source", "NSE filings") if y is not None else None,
            "annual": _frame_rows(y, 3)}


def compare_stocks(symbols: list[str], ctx: dict) -> dict:
    syms = [s for s in symbols[:4]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        res = list(pool.map(lambda s: get_stock(s, ctx), syms))
    rows = []
    for r in res:
        if "error" in r or "price" not in r:
            rows.append({"symbol": r.get("symbol", "?"), "note": r.get("error") or r.get("note")})
            continue
        rows.append({"symbol": r["symbol"], "name": r["name"], "listed_on": r["listed_on"], "price": r["price"]["last"],
                     "return_1y_pct": r["price"]["return_1y_pct"], "volatility_pct": r["price"]["volatility_pct"],
                     **{k: r["fundamentals"].get(k) for k in ("pe", "pb", "roe_pct", "debt_to_equity", "profit_margin_pct",
                                                              "revenue_growth_pct", "market_cap")},
                     "scorecard": f"{r['scorecard']['action']} {r['scorecard']['score']}",
                     "sentiment": r["sentiment"]["overall"], "decision": r["decision"]["final"]})
    return {"comparison": rows}


INDICES = {"NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "NIFTY Bank": "^NSEBANK", "NIFTY IT": "^CNXIT",
           "NIFTY Pharma": "^CNXPHARMA", "NIFTY Auto": "^CNXAUTO", "NIFTY FMCG": "^CNXFMCG", "NIFTY Metal": "^CNXMETAL",
           "NIFTY Energy": "^CNXENERGY", "NIFTY Realty": "^CNXREALTY", "India VIX": "^INDIAVIX"}
_MKT: dict = {}


def market_overview() -> dict:
    hit = _MKT.get("v")
    if hit and time.time() - hit[0] < 900:
        return hit[1]
    import yfinance as yf
    try:
        raw = yf.download(list(INDICES.values()), period="1y", auto_adjust=True, progress=False, threads=True)["Close"]
    except Exception as exc:
        return {"error": f"Index data unavailable ({exc})."}
    rows = []
    for name, t in INDICES.items():
        if t not in raw:
            continue
        s = raw[t].dropna()
        if len(s) < 2:
            continue
        def ch(n):
            return _r((s.iloc[-1] / s.iloc[-1 - n] - 1) * 100, 2) if len(s) > n else None
        rows.append({"index": name, "level": _r(s.iloc[-1]), "date": str(s.index[-1])[:10], "1d_pct": ch(1),
                     "21_trading_days_pct": ch(21), "1y_pct": _r((s.iloc[-1] / s.iloc[0] - 1) * 100, 1)})
    out = {"indices": rows, "source": "NSE and BSE index levels via Yahoo Finance"}
    _MKT["v"] = (time.time(), out)
    return out


def portfolio_scenario(changes: list[dict], ctx: dict) -> dict:
    """changes: [{"target": SYMBOL | sector name | "ALL", "change_pct": -10}]"""
    hold = ctx["holdings"]
    if not hold:
        return {"error": "No holdings."}
    impact = []
    total_now = sum(h["qty"] * h["last_price"] for h in hold)
    total_new = 0.0
    for h in hold:
        pct = 0.0
        for c in changes or []:
            t = str(c.get("target", "")).upper()
            if t in ("ALL", "MARKET", "PORTFOLIO") or t == h["symbol"].upper() or t == str(h.get("sector_group") or "").upper():
                pct += float(c.get("change_pct") or 0)
        now = h["qty"] * h["last_price"]
        new = now * (1 + pct / 100)
        total_new += new
        if pct:
            impact.append({"symbol": h["symbol"], "change_pct": pct, "value_now": _r(now), "value_after": _r(new),
                           "rupee_change": _r(new - now)})
    return {"value_now": _r(total_now), "value_after": _r(total_new), "rupee_change": _r(total_new - total_now),
            "portfolio_change_pct": _r((total_new / total_now - 1) * 100), "affected": impact,
            "note": "Simple what-if: each affected holding is moved by the given % from today's price."}


def get_portfolio(section: str, ctx: dict) -> dict:
    if section == "strategies":
        return {"risk_profile": ctx.get("risk_profile"), "strategies": ctx.get("strategies"),
                "recommended": ctx.get("recommended_strategy")}
    if section == "bonds":
        return {"tax_slab_pct": ctx.get("user_tax_slab_pct"), "tax_free_bonds": ctx.get("tax_free_bonds")}
    hold = ctx["holdings"]
    if section == "sectors":
        by = {}
        for h in hold:
            by[h.get("sector_group") or "Other"] = by.get(h.get("sector_group") or "Other", 0) + h["weight_pct"]
        return {"sector_weights_pct": {k: round(v, 1) for k, v in sorted(by.items(), key=lambda x: -x[1])}}
    return {"totals": ctx["portfolio"], "holdings": [
        {"symbol": h["symbol"], "name": h["name"], "qty": h["qty"], "avg": _r(h["avg_price"]), "last": _r(h["last_price"]),
         "pnl_pct": h["pnl_pct"], "weight_pct": h["weight_pct"], "sector": h.get("sector_group"),
         "return_1y_pct": _r(h.get("return_1y_pct"), 1), "risk_pct": _r(h.get("risk_pct"), 1),
         "scorecard": f"{h['signal']} {h['signal_score']}", "sentiment": (h.get("sentiment") or {}).get("overall"),
         "final_decision": (h.get("final_decision") or {}).get("action")} for h in hold]}


# ------------------------------------------------------------------ schemas
def _fn(name, desc, props, req=()):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(req)}}}


S, A = {"type": "string"}, {"type": "array", "items": {"type": "string"}}
SCHEMAS = [
    _fn("get_portfolio", "The user's Zerodha portfolio. section: holdings (default) | sectors | strategies | bonds.",
        {"section": {"type": "string", "enum": ["holdings", "sectors", "strategies", "bonds"]}}),
    _fn("get_stock", "Full snapshot of ANY NSE- or BSE-listed stock (held or not): NSE and BSE prices, risk/return, "
        "fundamentals, analyst target, scorecard, multi-model FinBERT sentiment, decision, peer/bond alternatives.",
        {"symbol": {**S, "description": "NSE symbol, BSE ticker, BSE scrip code or company name"}}, ["symbol"]),
    _fn("search_documents", "Hybrid search (BM25 + finance embeddings) over indexed news, NSE/BSE filings, results, "
        "analyst notes, retail posts, company profiles and Indian-market reference notes (tax, settlement, ratios).",
        {"query": S, "symbols": A, "doc_types": {"type": "array", "items": {"type": "string", "enum": [
            "news", "filing", "results", "price", "analyst", "social", "profile", "fundamentals", "macro", "knowledge"]}},
         "days": {"type": "integer"}}, ["query"]),
    _fn("get_live_news", "Search today's news (Google News, India) for a stock, sector or macro topic; each headline "
        "is scored by ProsusAI/finbert.", {"query": S, "symbol": S, "days": {"type": "integer"}}, ["query"]),
    _fn("get_financial_results", "Quarterly and annual revenue/profit from the company's exchange filings.",
        {"symbol": S}, ["symbol"]),
    _fn("compare_stocks", "Side-by-side metrics for 2-4 NSE/BSE stocks.", {"symbols": A}, ["symbols"]),
    _fn("market_overview", "NIFTY 50, SENSEX, sector indices and India VIX: level, 1-day, 1-month, 1-year change.", {}),
    _fn("portfolio_scenario", "What-if on the user's portfolio: move holdings by a %. target = symbol, sector or ALL.",
        {"changes": {"type": "array", "items": {"type": "object", "properties": {
            "target": S, "change_pct": {"type": "number"}}, "required": ["target", "change_pct"]}}}, ["changes"]),
    _fn("find_stock", "Find NSE/BSE listed companies by name or code.", {"query": S}, ["query"]),
]

LABELS = {"get_portfolio": "Reading your portfolio", "get_stock": "Analysing {symbol}",
          "search_documents": "Searching filings, news and notes for “{query}”", "get_live_news": "Fetching live news: {query}",
          "get_financial_results": "Reading {symbol}'s financial results", "compare_stocks": "Comparing {symbols}",
          "market_overview": "Checking NIFTY 50, SENSEX and sector indices", "portfolio_scenario": "Running a what-if on your portfolio",
          "find_stock": "Looking up “{query}” on NSE and BSE"}


def label(name: str, args: dict) -> str:
    try:
        return LABELS.get(name, name).format(**{k: (", ".join(v) if isinstance(v, list) else v) for k, v in args.items()})
    except (KeyError, IndexError):
        return LABELS.get(name, name).split(":")[0].split(" {")[0]


def run(name: str, args: dict, ctx: dict) -> str:
    try:
        if name == "get_portfolio":
            res = get_portfolio(args.get("section") or "holdings", ctx)
        elif name == "get_stock":
            res = get_stock(args["symbol"], ctx)
        elif name == "search_documents":
            res = search_documents(args["query"], args.get("symbols"), args.get("doc_types"), args.get("days"))
        elif name == "get_live_news":
            res = get_live_news(args["query"], args.get("symbol"), int(args.get("days") or 14))
        elif name == "get_financial_results":
            res = get_financial_results(args["symbol"])
        elif name == "compare_stocks":
            res = compare_stocks(args.get("symbols") or [], ctx)
        elif name == "market_overview":
            res = market_overview()
        elif name == "portfolio_scenario":
            res = portfolio_scenario(args.get("changes") or [], ctx)
        elif name == "find_stock":
            res = find_stock(args["query"])
        else:
            res = {"error": f"Unknown tool {name}"}
    except KeyError as exc:
        res = {"error": f"Missing argument {exc}"}
    except Exception as exc:
        log.exception("tool %s failed", name)
        res = {"error": f"{name} failed: {type(exc).__name__}: {str(exc)[:150]}"}
    text = json.dumps(res, ensure_ascii=False, default=str, separators=(",", ":"))
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + "…(truncated)"
