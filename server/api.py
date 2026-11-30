"""JSON API for the React frontend.

Run:  uvicorn server.api:app --port 8000        (from the project root)
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import core  # noqa: F401  (loads .env and puts the project on sys.path)
from .core import BENCH
from .util import check_text, clean, clear_all_caches, crore, inr, num, ok, pct, series_points, ttl_cache

import chatbot  # noqa: E402
import llm  # noqa: E402
from analysis import (ai_analyst, evidence, grounding, metrics, peer_ai, peer_analysis,  # noqa: E402
                      peer_discovery, recommendation, screener, sentiment, strategies)
from data import bonds as bonds_data  # noqa: E402
from data import market, nse, nse_archive  # noqa: E402
from data import universe as nse_universe  # noqa: E402

app = FastAPI(title="Portfolio Lens API")
SLABS = [0, 5, 10, 15, 20, 25, 30]


def J(o) -> JSONResponse:
    return JSONResponse(clean(o))


_CITE = re.compile(r"\s*【[^】]*】")


def nocite(x):
    """Drop web-search citation markers such as 【1†L40-L42】 from AI-written text."""
    return _CITE.sub("", x) if isinstance(x, str) else x


def _portfolio(source: str) -> dict:
    try:
        return core.portfolio(source)
    except core.NoHoldings as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:  # broker or market failure -> readable error for the UI
        raise HTTPException(503, f"Couldn't load the portfolio: {exc}") from exc


@app.get("/api/kite/login")
def kite_login():
    """Send the browser to Zerodha's login page; Zerodha redirects back to /callback."""
    import os

    from broker.kite import KiteBroker
    key = os.getenv("KITE_API_KEY")
    if not key:
        raise HTTPException(500, "KITE_API_KEY is missing from .env")
    return RedirectResponse(KiteBroker.login_url(key))


@app.get("/callback")
def kite_callback(request_token: str | None = None, status: str | None = None):
    """Kite Connect login redirect: swap request_token for today's access token and save it."""
    import os

    from dotenv import set_key

    from broker.kite import KiteBroker
    if not request_token or status not in (None, "success"):
        raise HTTPException(400, f"Kite login did not succeed (status={status}).")
    try:
        access = KiteBroker.exchange_request_token(
            os.environ["KITE_API_KEY"], os.environ["KITE_API_SECRET"], request_token)
        os.environ["KITE_ACCESS_TOKEN"] = access
        set_key(str(core.ROOT / ".env"), "KITE_ACCESS_TOKEN", access, quote_mode="never")
        p = KiteBroker()._kite.profile()
    except Exception as exc:
        raise HTTPException(400, f"Kite token exchange failed: {exc}") from exc
    clear_all_caches()
    print(f"Zerodha connected as {p.get('user_name')} ({p.get('user_id')}); token valid until ~6 AM.")
    return RedirectResponse("/?kite=connected")


@app.on_event("startup")
def _warm():
    # FinBERT takes a while to load the first time; start it in the background.
    threading.Thread(target=core.warm_sentiment, daemon=True).start()
    # RAG agent: load the embedding model, Indian-market reference notes and the BSE filings feed.
    from rag import agent as rag_agent
    threading.Thread(target=rag_agent.warm, daemon=True).start()


# ================================================================ meta
@app.get("/api/meta")
def meta():
    return J({
        "llm_configured": llm.is_configured(), "model": chatbot.active_model(),
        "profiles": {k: v["desc"] for k, v in strategies.PROFILES.items()},
        "slabs": SLABS, "sources": {"mock": "Zerodha — evaluation portfolio", "kite": "Zerodha Kite — live", "angel": "Angel One — live"},
    })


@app.post("/api/refresh")
def refresh():
    clear_all_caches()
    return {"ok": True}


@ttl_cache(6 * 3600)
def _listed() -> list[dict]:
    """Every company listed on NSE and/or BSE (one row per ISIN; BSE-only companies by BSE ticker)."""
    from data import exchanges
    try:
        t = exchanges.table()
        if not t.empty:
            return [{"symbol": r.symbol, "name": r.name, "exch": r.exchanges or "NSE"} for r in t.itertuples()]
    except Exception:
        pass
    lst = nse_universe.all_listed()
    return [] if lst.empty else [r | {"exch": "NSE"} for r in lst[["symbol", "name"]].to_dict("records")]


@app.get("/api/symbols")
def symbols(source: str = "kite"):
    try:
        P = _portfolio(source)
        held = [{"symbol": s, "name": P["infos"].get(s, {}).get("shortName") or s, "held": True} for s in P["hold_syms"]]
    except HTTPException:  # not logged in / no holdings: search still lists every NSE stock
        held = []
    hs = {h["symbol"] for h in held}
    return J(held + [r | {"held": False} for r in _listed() if r["symbol"] not in hs])


# ================================================================ portfolio / overview
@app.get("/api/portfolio")
def portfolio(source: str = "kite"):
    P = _portfolio(source)
    hdf, analyses, prices = P["hdf"], P["analyses"], P["prices"]
    tot_inv, tot_val = hdf["invested"].sum(), hdf["current_value"].sum()
    tot_pnl, tot_day = tot_val - tot_inv, hdf["day_change"].sum()

    rows = []
    for r in hdf.itertuples():
        a = analyses.get(r.tradingsymbol)
        op = core.cached_opinion(a) if a else None
        fin = core.final_call(a) if a else None
        rows.append({
            "symbol": r.tradingsymbol, "name": r.name, "qty": r.quantity, "avg": r.average_price,
            "ltp": r.last_price, "value": r.current_value, "invested": r.invested, "pnl": r.pnl,
            "pnl_pct": r.pnl_pct, "day_pct": r.day_change_pct, "weight": r.current_value / tot_val * 100,
            "risk_pct": a["rr"].get("volatility_pct") if a else None,
            "risk": metrics.risk_label(a["rr"].get("volatility_pct")) if a else "Unknown",
            "sentiment": a["sentiment"]["score"] if a else None,
            "sentiment_label": a["sentiment"]["label"] if a else None,
            "score": a["verdict"].score if a else None,
            "scorecard": a["verdict"].action if a else None,
            "ai": op["action"] if op else None,
            "final": fin["action"] if fin else None, "agreement": fin["agreement"] if fin else "",
        })

    cols = [s for s in P["hold_syms"] if s in prices.columns]
    qty = hdf.set_index("tradingsymbol")["quantity"]
    port = (prices[cols] * qty[cols]).sum(axis=1)
    idx = pd.DataFrame({"port": port / port.iloc[0] * 100})
    if BENCH in prices:
        idx["bench"] = prices[BENCH] / prices[BENCH].dropna().iloc[0] * 100
    idx = idx.ffill().dropna(subset=["port"])
    chart = [{"d": i.strftime("%Y-%m-%d"), "port": round(float(v.port), 2),
              "bench": round(float(v.bench), 2) if "bench" in idx and ok(v.bench) else None}
             for i, v in idx.iterrows()]

    sig = pd.Series([r["scorecard"] for r in rows]).value_counts()
    riskiest = max((r for r in rows if r["risk_pct"] is not None), key=lambda r: r["risk_pct"], default=None)
    biggest = max(rows, key=lambda r: r["value"])
    return J({
        "broker": P["broker"],
        "totals": {"value": tot_val, "invested": tot_inv, "pnl": tot_pnl, "pnl_pct": tot_pnl / tot_inv * 100,
                   "day": tot_day, "day_pct": tot_day / (tot_val - tot_day) * 100},
        "glance": {"buy": int(sig.get("BUY", 0)), "hold": int(sig.get("HOLD", 0)), "sell": int(sig.get("SELL", 0)),
                   "riskiest": riskiest["symbol"] if riskiest else None,
                   "biggest": biggest["symbol"], "biggest_pct": biggest["weight"]},
        "rows": rows, "chart": chart,
    })


# ================================================================ AI analyst opinion
def _op_payload(op: dict | None) -> dict | None:
    if not op:
        return None
    cited = sorted({c for p in op["positives"] + op["negatives"] for c in p["evidence"]}, key=lambda c: int(c[1:]))
    return {k: op.get(k) for k in ("action", "confidence", "summary", "positives", "negatives", "better_alternative",
                                   "watch", "model", "dropped_uncited", "citations_corrected")} | {
        "check": check_text(op["fact_check"]), "cited": ai_analyst.cited_text(cited, op["evidence_text"])}


@app.post("/api/ai-opinion/{symbol}")
def ai_opinion(symbol: str, source: str = "kite", slab: int = 30):
    symbol = nse_universe.normalize(symbol)
    a, held = core.get_analysis(symbol, source)
    if a is None:
        raise HTTPException(404, f"Couldn't find {symbol} on NSE.")
    op, err = core.ai_opinion(a, held, slab)
    return J({"opinion": _op_payload(op), "error": err, "final": core.final_call(a)})


# ================================================================ stock deep dive
@app.get("/api/stock/{symbol}")
def stock(symbol: str, source: str = "kite"):
    symbol = nse_universe.normalize(symbol)
    a, held = core.get_analysis(symbol, source)
    if a is None:
        raise HTTPException(404, f"Couldn't find {symbol} on NSE. Use the symbol you see in Kite, e.g. INFY or ITC.")
    info, v, rr, sent = a["info"], a["verdict"], a["rr"], a["sentiment"]
    op = core.cached_opinion(a)

    px = a["prices"][symbol].dropna()
    ma50, ma200 = px.rolling(50).mean(), px.rolling(200).mean()
    price = [{"d": i.strftime("%Y-%m-%d"), "p": round(float(p), 2),
              "ma50": round(float(ma50[i]), 2) if ok(ma50[i]) else None,
              "ma200": round(float(ma200[i]), 2) if ok(ma200[i]) else None} for i, p in px.items()]

    mc = info.get("marketCap")
    mc_cr = mc / 1e7 if mc else None
    size = ("Large company" if mc_cr and mc_cr > 1e5 else "Mid-sized company" if mc_cr and mc_cr > 3e4
            else "Small company" if mc_cr else "")
    med = a["medians"]
    key_numbers = [
        ("Company size", crore(mc_cr), f"{size} (total value of all its shares)."),
        ("P/E ratio", num(info.get("trailingPE")), f"Price paid per ₹1 of yearly profit. Peers: {num(med.get('pe'))}. Lower is cheaper."),
        ("Price / Book", num(info.get("priceToBook"), 2), f"Price vs the company's net assets. Peers: {num(med.get('pb'), 2)}."),
        ("Return on equity", pct(info.get("returnOnEquity"), 1, False), "Profit made on shareholders' money. 15%+ is good."),
        ("Debt / Equity", num(info.get("debtToEquity"), 2, "×"), "Borrowed vs own money. Below 1× is comfortable (not meaningful for banks)."),
        ("Profit margin", pct(info.get("profitMargins"), 1, False), "Profit kept from every ₹100 of sales."),
        ("Sales growth", pct(info.get("revenueGrowth")), "Revenue change vs the same period last year."),
        ("Dividend yield", pct(info.get("dividendYield"), 2, False), "Cash paid each year as a % of the price."),
        ("Volatility (1Y)", pct(rr.get("volatility_pct"), 0, False), f"{metrics.risk_label(rr.get('volatility_pct'))} risk. FD ≈ 0%, NIFTY ≈ 12-15%."),
        ("Max drawdown (1Y)", pct(rr.get("max_drawdown_pct"), 0), "Biggest drop from a high in the last year."),
        ("Beta", num(rr.get("beta"), 2), "Move per 1% move in the market. Above 1 is jumpier than the market."),
        ("52-week range", f"₹{num(info.get('fiftyTwoWeekLow'), 2)} – ₹{num(info.get('fiftyTwoWeekHigh'), 2)}", "Lowest and highest price in the past year."),
    ]

    yearly, quarterly, off = core.load_financials(symbol)

    def fin_rows(df, fy=False):
        if df is None or df.empty:
            return []
        links = df.attrs.get("links", {})
        return [{"period": f"FY{i}" if fy and str(i).isdigit() else str(i), "revenue": r.get("Revenue"),
                 "profit": r.get("Net Profit"), "exceptional": r.get("Exceptional"), "link": links.get(i)}
                for i, r in df.iterrows()]

    def fin_meta(df):
        return {"source": (df.attrs.get("source") if df is not None and not df.empty else None),
                "basis": df.attrs.get("basis") if df is not None and not df.empty else None}

    pillars = [{"key": k, "label": recommendation.PILLAR_NAMES[k], "weight": int(recommendation.WEIGHTS[k] * 100),
                "score": p.score, "reasons": [{"tone": t, "text": x} for t, x in p.reasons]}
               for k, p in v.pillars.items()]
    return J({
        "symbol": symbol, "name": info.get("longName") or info.get("shortName") or symbol,
        "group": a["group"] or info.get("sector") or "",
        "held": ({"qty": int(held["quantity"]), "avg": held["average_price"], "ltp": held["last_price"],
                  "pnl": held["pnl"], "pnl_pct": held["pnl_pct"]} if held else None),
        "verdict": {"action": v.action, "score": v.score, "confidence": v.confidence, "summary": v.summary,
                    "pillars": pillars},
        "sentiment": {"label": sent["label"], "score": sent["score"]},
        "opinion": _op_payload(op), "final": core.final_call(a), "llm_configured": llm.is_configured(),
        "price": price, "key_numbers": [{"label": l, "value": val, "note": n} for l, val, n in key_numbers],
        "yearly": fin_rows(yearly, fy=True), "quarterly": fin_rows(quarterly),
        "fin_meta": {"yearly": fin_meta(yearly), "quarterly": fin_meta(quarterly),
                     "revenue_label": off.get("revenue_label") or "Revenue", "filings_api": off.get("source")},
        "crosscheck": core.crosscheck(symbol, off),
        "filings": core.load_announcements(symbol),
        "links": {"nse": nse.company_page(symbol), "filings": nse.filings_page(symbol),
                  "screener": nse.screener_page(symbol)},
        "about": info.get("longBusinessSummary"),
    })


# ================================================================ peer analysis
def _peer_core(symbol: str, slab: int, web: bool):
    R = core.peer_run(symbol, slab, web)
    T = R["table"]
    if T.empty or symbol not in set(T["symbol"]):
        raise HTTPException(422, f"Not enough price history for {symbol} on NSE/Yahoo to run a peer analysis.")
    return R, T


def _horizon(T, symbol, horizon):
    me = T[T["symbol"] == symbol].iloc[0]
    warning = None
    rc, vc, sc = peer_analysis.horizon_cols(horizon)
    if not ok(me.get(rc)):
        warning = f"{symbol} has less than 3 years of history, so 1Y is shown instead."
        horizon = "1Y"
        rc, vc, sc = peer_analysis.horizon_cols("1Y")
    return me, horizon, rc, vc, sc, warning


def _best_peers(T, symbol, sc):
    stocks_T = T[T["kind"].isin(["You", "Peer stock"])]
    return stocks_T[stocks_T["symbol"] != symbol].sort_values(sc, ascending=False)["symbol"].head(6).tolist()


@app.get("/api/peers/{symbol}")
def peers(symbol: str, horizon: str = "1Y", slab: int = 30, web: bool = True, source: str = "kite"):
    symbol = nse_universe.normalize(symbol)
    R, T = _peer_core(symbol, slab, web)
    me, horizon, rc, vc, sc, warning = _horizon(T, symbol, horizon)
    alts = peer_analysis.classify(T, symbol, horizon)
    cells = peer_analysis.grid(alts, horizon, per_cell=4)
    f, info = R["found"], R["info"]

    # scorecard
    stocks_T = T[T["kind"].isin(["You", "Peer stock"])]
    score_cols = [c for c in T.columns if c.startswith("score_")]
    ps = stocks_T.set_index("symbol")["peer_score"] if "peer_score" in stocks_T else pd.Series(dtype=float)
    rank = int(ps.rank(ascending=False, method="min")[symbol]) if ok(ps.get(symbol)) else None

    # map
    points = [{"symbol": r["symbol"], "name": r["name"], "kind": r["kind"], "x": r[vc], "y": r[rc],
               "sharpe": r.get(sc)} for _, r in T.iterrows() if ok(r.get(rc)) and ok(r.get(vc))]

    # grid
    grid_out = []
    for (kcat, rcat), title in peer_analysis.CELL_TITLE.items():
        d = cells.get((kcat, rcat), pd.DataFrame())
        tone, blurb = peer_analysis.CELL_VERDICT[(kcat, rcat)]
        n_all = int((alts["cell"] == (kcat, rcat)).sum()) if not alts.empty else 0
        items = [{"symbol": x["symbol"], "name": x["name"], "kind": x["kind"], "ret": x[rc], "vol": x[vc],
                  "tag": x["tag"], "why": nocite(x.get("why")), "ytm": x.get("ytm_pct"),
                  "explain": peer_analysis.explain(me, x, horizon)} for _, x in d.iterrows()]
        grid_out.append({"risk": kcat, "ret": rcat, "title": title, "tone": tone, "blurb": blurb,
                         "count": n_all, "items": items})

    # ratio tables
    ratio_groups = []
    for grp, rows_ in peer_analysis.RATIO_GROUPS.items():
        fixed_ok = grp in ("Returns", "Risk", "Risk-adjusted")
        d = T[T["kind"].isin(["You", "Peer stock"] + (["Debt ETF", "Tax-free bond"] if fixed_ok else []))]
        cols_ = [(c, lab, hib, fmt, h) for c, lab, hib, fmt, h in rows_ if c in d.columns]
        if not cols_:
            continue
        med = {c: pd.to_numeric(d.loc[d["kind"] == "Peer stock", c], errors="coerce").median() for c, *_ in cols_}
        ratio_groups.append({
            "name": grp,
            "columns": [{"col": c, "label": lab, "hib": hib, "fmt": fmt, "help": h} for c, lab, hib, fmt, h in cols_],
            "rows": [{"symbol": r["symbol"], "name": r["name"], "kind": r["kind"],
                      "values": {c: r.get(c) for c, *_ in cols_}} for _, r in d.iterrows()],
            "median": med,
        })

    rt = peer_analysis.rank_table(T, symbol)

    def fc(c, v):
        return "–" if not ok(v) else (peer_analysis.fmt_value(c, v) if c in peer_analysis.ALL_METRICS else f"{v:.1f}")
    ranks = [] if rt.empty else [
        {"group": r["group"], "metric": r["metric"], "you": fc(r["col"], r["you"]),
         "median": fc(r["col"], r["peer_median"]),
         "best": f"{fc(r['col'], r['best'])} ({r['best_symbol']})" if r["best_symbol"] else "–",
         "rank": f"#{int(r['rank'])} of {r['of']}" if ok(r["rank"]) else "–"} for _, r in rt.iterrows()]

    facts = peer_analysis.fact_lines(T, symbol, alts, cells, horizon)
    core.PEER_FACTS[symbol] = facts
    ai_res = core.PEER_AI.get((symbol, horizon, len(facts), facts[0]))

    try:
        hdf = _portfolio(source)["hdf"].set_index("tradingsymbol")
        holding_value = float(hdf.loc[symbol, "current_value"]) if symbol in hdf.index else None
    except HTTPException:
        holding_value = None
    best = _best_peers(T, symbol, sc)
    peer_rows = T[T["kind"] == "Peer stock"]

    return J({
        "symbol": symbol, "horizon": horizon, "warning": warning,
        "header": {"name": info.get("longName") or symbol, "sector": info.get("sector"),
                   "industry": info.get("industry"), "nse_industry": f["nse_industry"],
                   "business": nocite(f["llm"].get("business")), "segments": f["llm"].get("segments") or [],
                   "n_stock": int((T["kind"] == "Peer stock").sum()), "n_etf": int((T["kind"] == "Debt ETF").sum()),
                   "n_bond": int((T["kind"] == "Tax-free bond").sum())},
        "discovery": {"steps": R["steps"], "queries": f["llm"].get("queries") or [],
                      "fetched": f["llm"].get("fetched"), "model": f["llm"].get("model"),
                      "mode": f["llm"].get("mode"), "n_candidates": len(f["candidates"]),
                      "peers": [{"symbol": r["symbol"], "name": r["name"], "industry": r.get("industry"),
                                 "sources": r.get("sources"), "why": nocite(r.get("why"))} for _, r in peer_rows.iterrows()],
                      "dropped": [{"raw": k, "why": w} for k, w in dict(R["dropped"]).items()]},
        "scorecard": {"overall": me.get("peer_score"), "rank": rank, "of": int(ps.notna().sum()),
                      "groups": [{"name": c.replace("score_", ""), "value": me.get(c)} for c in score_cols]},
        "map": {"points": points, "me": {"x": me[vc], "y": me[rc]},
                "risk_band": [me[vc] * peer_analysis.RISK_SIMILAR[0], me[vc] * peer_analysis.RISK_SIMILAR[1]],
                "ret_band": [me[rc] - peer_analysis.RETURN_SIMILAR_PTS, me[rc] + peer_analysis.RETURN_SIMILAR_PTS],
                "ret_similar_pts": peer_analysis.RETURN_SIMILAR_PTS,
                "risk_similar_pct": (1 - peer_analysis.RISK_SIMILAR[0]) * 100},
        "me": {"ret": me[rc], "vol": me[vc]},
        "grid": grid_out, "ratios": ratio_groups, "ranks": ranks,
        "best_peers": best, "perf_options": [s for s in T["symbol"] if s in R["prices"].columns and s != symbol],
        "holding_value": holding_value, "ai": _peer_ai_payload(ai_res), "llm_configured": llm.is_configured(),
    })


def _peer_ai_payload(res: dict | None) -> dict | None:
    if not res:
        return None
    return {k: res.get(k) for k in ("verdict", "summary", "watch", "strengths", "weaknesses", "top_alternatives",
                                    "dropped", "citations_corrected", "model", "facts")} | {"check": check_text(res["check"])}


@app.get("/api/peers/{symbol}/performance")
def peer_performance(symbol: str, period: str = "1Y", compare: str = "", slab: int = 30, web: bool = True):
    symbol = nse_universe.normalize(symbol)
    R, _ = _peer_core(symbol, slab, web)
    show = [s for s in compare.split(",") if s]
    days = {"1Y": 252, "3Y": 756, "5Y": 1260}.get(period, 252)
    cols = [c for c in [symbol, *show, BENCH] if c in R["prices"].columns]
    px = R["prices"][cols].iloc[-days:]
    out = {}
    for c in cols:
        s = px[c].dropna()
        if len(s):
            out["NIFTY 50" if c == BENCH else c] = series_points(s / s.iloc[0] * 100, 2)
    return J({"series": out, "target": symbol})


@app.post("/api/peers/{symbol}/ai")
def peer_ai_run(symbol: str, horizon: str = "1Y", slab: int = 30, web: bool = True):
    symbol = nse_universe.normalize(symbol)
    R, T = _peer_core(symbol, slab, web)
    me, horizon, *_ = _horizon(T, symbol, horizon)
    alts = peer_analysis.classify(T, symbol, horizon)
    cells = peer_analysis.grid(alts, horizon, per_cell=4)
    facts = peer_analysis.fact_lines(T, symbol, alts, cells, horizon)
    core.PEER_FACTS[symbol] = facts
    key = (symbol, horizon, len(facts), facts[0])
    if key not in core.PEER_AI:
        try:
            core.PEER_AI[key] = peer_ai.analyse(symbol, facts)
        except llm.LLMError as exc:
            raise HTTPException(503, f"AI peer analyst unavailable: {exc}") from exc
    return J(_peer_ai_payload(core.PEER_AI[key]))


@app.post("/api/peers/{symbol}/rerun")
def peer_rerun(symbol: str):
    symbol = nse_universe.normalize(symbol)
    if peer_discovery.CACHE.exists():
        for f in peer_discovery.CACHE.glob(f"{symbol}.json"):
            f.unlink()
    core.peer_run.clear()
    return {"ok": True}


@ttl_cache(1800)
def _scored_news(pairs: tuple[tuple[str, str | None], ...]) -> dict[str, list[dict]]:
    got = core.load_news(pairs)
    out = {}
    for sym, items in got.items():
        items = items[:12]
        scores = sentiment.score_texts([i["title"] for i in items])
        out[sym] = [i | {"score": s["score"], "label": sentiment.label(s["score"])} for i, s in zip(items, scores)]
    return out


@app.get("/api/peers/{symbol}/news")
def peer_news(symbol: str, horizon: str = "1Y", slab: int = 30, web: bool = True):
    symbol = nse_universe.normalize(symbol)
    R, T = _peer_core(symbol, slab, web)
    _, _, _, _, sc, _ = _horizon(T, symbol, horizon)
    syms = [symbol] + _best_peers(T, symbol, sc)[:3]
    names = T.set_index("symbol")["name"]
    nw = _scored_news(tuple((s, names.get(s)) for s in syms))
    out = []
    for s in syms:
        items = nw.get(s, [])
        avg = sum(i["score"] for i in items) / len(items) if items else None
        out.append({"symbol": s, "avg": avg, "label": sentiment.label(avg) if avg is not None else "No news",
                    "items": [{"title": i["title"], "link": i["link"], "source": i["source"],
                               "date": i["published"].strftime("%d %b") if i.get("published") else "",
                               "score": i["score"], "label": i["label"]} for i in items]})
    return J({"stocks": out, "links": {"nse": nse.company_page(symbol), "filings": nse.filings_page(symbol),
                                        "screener": nse.screener_page(symbol)}})


# ================================================================ screener
SCREEN_COLS = ["ret_1y", "ret_3y", "vol_1y", "sharpe_1y", "mdd_1y", "pe", "pb", "ev_ebitda", "roe", "net_margin",
               "rev_growth", "de", "div_yield", "mcap_cr", "analyst_upside", "peer_score"]
SCOPES = {"NIFTY 500": ("nifty500",), "NIFTY Total Market (750)": ("nifty500", "total_market"),
          "Total Market + Microcap 250 (~1,000)": ("nifty500", "total_market", "microcap250")}


@ttl_cache(6 * 3600)
def _screen_data(symbols: tuple[str, ...]) -> pd.DataFrame:
    inf = market.get_infos_cached(list(symbols), max_workers=6)
    px = market.get_history(list(symbols) + [BENCH], "3y")
    bench_ = px[BENCH] if BENCH in px.columns else None
    return peer_analysis.build("", px, bench_, inf, {s: "Peer stock" for s in symbols})


@app.get("/api/screener/meta")
def screener_meta():
    U = nse_universe.index_universe()
    cols = [{"col": c, "label": peer_analysis.ALL_METRICS[c][0] if c in peer_analysis.ALL_METRICS else "Score",
             "fmt": peer_analysis.ALL_METRICS[c][2] if c in peer_analysis.ALL_METRICS else "%.0f",
             "help": peer_analysis.ALL_METRICS[c][3] if c in peer_analysis.ALL_METRICS else "Overall score vs the screened set",
             "hib": peer_analysis.ALL_METRICS[c][1] if c in peer_analysis.ALL_METRICS else True}
            for c in SCREEN_COLS]
    return J({"available": not U.empty, "industries": sorted(U["industry"].dropna().unique()) if not U.empty else [],
              "scopes": list(SCOPES), "columns": cols, "llm_configured": llm.is_configured()})


@app.post("/api/screener/translate")
def screener_translate(body: dict = Body(...)):
    U = nse_universe.index_universe()
    try:
        spec, model = screener.nl_to_spec(body.get("query", ""), sorted(U["industry"].dropna().unique()))
    except llm.LLMError as exc:
        raise HTTPException(503, f"AI unavailable ({exc}). Use the manual filters.") from exc
    return J(spec | {"model": model})


@app.post("/api/screener/run")
def screener_run(body: dict = Body(...)):
    U = nse_universe.index_universe()
    scope = body.get("scope") or "NIFTY 500"
    inds = body.get("industries") or []
    sort_by = body.get("sort_by") if body.get("sort_by") in SCREEN_COLS else "peer_score"
    asc = body.get("ascending")
    if asc is None:
        asc = peer_analysis.ALL_METRICS.get(sort_by, (0, True))[1] is False
    spec = {"industries": inds, "filters": body.get("filters") or [], "sort_by": sort_by,
            "ascending": bool(asc), "limit": int(body.get("limit") or 50)}
    pool = U[nse_universe.in_scope(U, SCOPES.get(scope, SCOPES["NIFTY 500"]))]
    if inds:
        pool = pool[pool["industry"].isin(inds)]
    n_pool = len(pool)
    base = {"n_pool": n_pool, "description": screener.describe(spec)}
    if n_pool == 0:
        return J(base | {"rows": [], "n_total": 0})
    if n_pool > 150 and not body.get("confirm"):
        return J(base | {"needs_confirm": True, "eta": f"{max(1, n_pool // 60)}-{max(2, n_pool // 30)} min"})
    SD = _screen_data(tuple(pool["symbol"]))
    if SD.empty:
        raise HTTPException(503, "No data came back from Yahoo Finance. Try again in a minute.")
    SD = SD.merge(pool[["symbol", "industry"]].rename(columns={"industry": "nse_industry"}), on="symbol", how="left")
    res = screener.apply(SD, spec | {"industries": []})
    keep = ["symbol", "name", "nse_industry"] + [c for c in SCREEN_COLS if c in res]
    # When nothing matches, say how many stocks each filter lets through on its own.
    per_filter = [] if len(res) else [
        {"filter": screener.describe({"filters": [f]}),
         "n": len(screener.apply(SD, {"filters": [f]}))} for f in spec["filters"]]
    return J(base | {"n_total": len(SD), "rows": res[keep], "per_filter": per_filter})


# ---------------------------------------------------------------- screener table (full universe)
from analysis import screener_table  # noqa: E402

TABLE_TTL = 6 * 3600
_TABLES: dict[str, dict] = {}   # scope -> {"status", "done", "total", "phase", "at", "rows", "error"}
_TABLE_LOCK = threading.Lock()


def _build_table(scope: str) -> None:
    job = _TABLES[scope]
    try:
        U = nse_universe.index_universe()
        pool = U[nse_universe.in_scope(U, SCOPES[scope])]
        job["total"] = len(pool)

        def prog(done, total, phase):
            job.update(done=done, total=total, phase=phase)

        df = screener_table.build_table(pool, prog)
        cols = [c for c in screener_table.COLUMNS if c in df.columns]
        job.update(rows=clean(df[cols].to_dict("records")), status="ready", at=time.time(), error=None)
    except Exception as exc:  # surfaced to the page; a retry starts a fresh build
        job.update(status="error", error=str(exc))


@app.get("/api/screener/table")
def screener_table_view(scope: str = "NIFTY 500", refresh: bool = False):
    """Every stock in the universe with all screener fields. Builds in the background on first call;
    poll until status == 'ready'. Cached for 6 hours."""
    if scope not in SCOPES:
        raise HTTPException(400, f"Unknown universe. Choose one of: {', '.join(SCOPES)}")
    with _TABLE_LOCK:
        job = _TABLES.get(scope)
        stale = job and job["status"] == "ready" and time.time() - job["at"] > TABLE_TTL
        if job is None or stale or refresh or job["status"] == "error":
            if not (job and job["status"] == "building"):
                job = _TABLES[scope] = {"status": "building", "done": 0, "total": 0, "phase": "starting",
                                        "at": 0.0, "rows": (job or {}).get("rows"), "error": None}
                threading.Thread(target=_build_table, args=(scope,), daemon=True).start()
    out = {k: job[k] for k in ("status", "done", "total", "phase", "error")}
    if job["status"] == "ready":
        out |= {"rows": job["rows"], "built_at": job["at"], "scope": scope}
    return JSONResponse(out)


# ================================================================ strategies
@app.get("/api/strategies")
def strategies_view(source: str = "kite", slab: int = 30, profile: str = "Balanced"):
    P = _portfolio(source)
    if profile not in strategies.PROFILES:
        profile = "Balanced"
    strats = core.strategy_set(source, slab)
    rec, reasons = strategies.recommend(strats, profile)
    shown = [s for s in strats if s.key in ("keep", rec.key)]
    shown += [s for s in strats if s not in shown and s.test_return_pct is not None][: max(0, 3 - len(shown))]
    return J({
        "total": P["hdf"]["current_value"].sum(), "profile": profile, "profile_desc": strategies.PROFILES[profile]["desc"],
        "recommended": {"key": rec.key, "name": rec.name, "idea": rec.idea, "reasons": reasons},
        "rows": [{"key": s.key, "name": s.name, "idea": s.idea, "vol": s.vol_pct, "test": s.test_return_pct,
                  "test_dd": s.test_drawdown_pct, "past": s.past_year_return_pct, "income": s.income_per_year,
                  "largest": s.largest_position_pct, "n": s.n_positions, "notes": s.notes} for s in strats],
        "curves": [{"name": s.name, "key": s.key, "points": series_points(s.test_curve, 2)}
                   for s in shown if s.test_curve is not None],
        "test_days": strategies.TEST_DAYS, "bond_move_pp": bonds_data.BOND_YIELD_MOVE_PP,
    })


# ================================================================ bonds
@app.get("/api/bonds")
def bonds_view(source: str = "kite", slab: int = 30):
    P = _portfolio(source)
    bond_df, prices, hdf = core.bonds(slab), P["prices"], P["hdf"]
    all_df = core.bonds_all(slab)
    port_cols = [s for s in P["hold_syms"] if s in prices.columns]
    q = hdf.set_index("tradingsymbol")["quantity"]
    port_ret = ((prices[port_cols].iloc[-1] * q[port_cols]).sum() / (prices[port_cols].iloc[0] * q[port_cols]).sum() - 1) * 100
    keep_vol = next(s for s in core.strategy_set(source, slab) if s.key == "keep").vol_pct
    cols = ["symbol", "series", "isin", "issuer", "label", "nse_name", "coupon_pct", "face_value", "maturity",
            "years_left", "price", "price_date", "price_source", "rating", "ytm_pct", "tax_equivalent_yield_pct",
            "current_yield_pct", "duration", "price_volatility_pct", "ex_date_last", "ex_drop", "next_coupon",
            "days_traded_20", "value_traded_20_cr", "status"]
    rows = all_df[[c for c in cols if c in all_df]] if not all_df.empty else pd.DataFrame()
    in_set = set(bond_df["symbol"]) if not bond_df.empty else set()
    base = {"slab": slab, "port_ret_1y": port_ret, "keep_vol": keep_vol, "move_pp": bonds_data.BOND_YIELD_MOVE_PP,
            "rows": [r | {"in_set": r["symbol"] in in_set} for r in clean(rows)],
            "sources": {
                "bhavcopy": nse_archive.BHAV_URL.format(d=all_df["fetched_on"].iloc[0].replace("-", "")) if not all_df.empty else None,
                "master": nse_archive.DEBT_MASTER_URL, "live": nse_archive.LIVE_BONDS_URL,
                "live_timestamp": all_df["nse_live_timestamp"].iloc[0] if not all_df.empty else None,
                "bhavcopy_date": all_df["fetched_on"].iloc[0] if not all_df.empty else None,
                "master_fetched_on": all_df["master_fetched_on"].iloc[0] if not all_df.empty else None},
            "rules": {"min_days_traded": bonds_data.MIN_DAYS_TRADED, "guard_days": bonds_data.EX_DATE_GUARD_DAYS,
                      "max_price_age": bonds_data.MAX_PRICE_AGE_DAYS}}
    if bond_df.empty:
        return J(base | {"available": False, "best": None})
    best = bond_df.iloc[0]
    return J(base | {
        "available": True, "n_set": len(bond_df),
        "best": {"label": best["label"], "ytm": best["ytm_pct"], "tey": best["tax_equivalent_yield_pct"]},
        "ytm_range": [bond_df["ytm_pct"].min(), bond_df["ytm_pct"].max()],
        "swing_range": [bond_df["price_volatility_pct"].min(), bond_df["price_volatility_pct"].max()],
    })


# ================================================================ sentiment
@app.get("/api/sentiment")
def sentiment_overview(source: str = "kite"):
    P = _portfolio(source)
    rows = [{"symbol": s, "score": a["sentiment"]["score"], "label": a["sentiment"]["label"]}
            for s, a in P["analyses"].items()]
    return J({"rows": sorted(rows, key=lambda r: r["score"]), "symbols": P["hold_syms"]})


@app.get("/api/sentiment/{symbol}")
def sentiment_detail(symbol: str, source: str = "kite"):
    a, _ = core.get_analysis(nse_universe.normalize(symbol), source)
    if a is None:
        raise HTTPException(404, "Unknown symbol")
    s = a["sentiment"]
    return J({
        "symbol": a["symbol"], "label": s["label"], "score": s["score"], "engine": s.get("engine"),
        "sources": [{"key": k, "name": evidence.SOURCES[k], "score": v["score"], "label": v["label"], "n": v["n"],
                     "n_scored": v["n_scored"], "weight": int(sentiment.SOURCE_WEIGHTS[k] * 100)}
                    for k, v in s["sources"].items()],
        "items": [{"source": h["source"], "label": h["label"], "text": h["text"], "link": h.get("link"),
                   "conf": max(h["probs"].values()) * 100 if h.get("probs") else None, "method": h["method"],
                   "meta": " · ".join(str(x) for x in (h.get("outlet"), h.get("date")) if x)} for h in s["items"]],
    })


# ================================================================ chat
def _chat_context(source: str, slab: int, profile: str, focus: str | None) -> dict:
    P = _portfolio(source)
    hdf, analyses = P["hdf"], P["analyses"]
    tot_inv, tot_val = hdf["invested"].sum(), hdf["current_value"].sum()
    tot_pnl, tot_day = tot_val - tot_inv, hdf["day_change"].sum()
    bond_df = core.bonds(slab)
    strats = core.strategy_set(source, slab)
    profile = profile if profile in strategies.PROFILES else "Balanced"
    rec, rec_reasons = strategies.recommend(strats, profile)
    ctx = {
        "data_source": P["broker"],
        "portfolio": {"invested": round(tot_inv, 2), "current_value": round(tot_val, 2), "pnl": round(tot_pnl, 2),
                      "pnl_pct": round(tot_pnl / tot_inv * 100, 2), "today_change": round(tot_day, 2)},
        "user_tax_slab_pct": slab, "risk_profile": profile, "focus": focus, "holdings": [],
        "tax_free_bonds": ([] if bond_df.empty else
                           bond_df.head(7)[["label", "indicative_ytm_pct", "tax_equivalent_yield_pct",
                                            "years_left", "rating"]].to_dict("records")),
        "strategies": [
            f"{s.name}: expected swing ±{s.vol_pct:.1f}% a year; "
            + (f"6-month out-of-sample test {s.test_return_pct:+.1f}% (worst dip {s.test_drawdown_pct:.1f}%); "
               if s.test_return_pct is not None else "not back-testable (uses today's signals); ")
            + f"tax-free bond return ₹{s.income_per_year:,.2f}/yr at yield to maturity; largest position {s.largest_position_pct:.0f}%. {s.idea}"
            for s in strats],
        "recommended_strategy": f"{rec.name} — " + " ".join(r.replace("**", "") for r in rec_reasons),
        "notes": ("All stock returns/risks are trailing 12 months. Tax-free bond yields are calculated from live "
                  "NSE prices of bonds whose official NSE name states they are tax-free (coupon and maturity "
                  "from NSE's debt master). Bond price risk = "
                  f"duration × an assumed {bonds_data.BOND_YIELD_MOVE_PP} pp yearly yield move. "
                  "Quarterly results come from the companies' NSE filings. "
                  "Signals come from a transparent scorecard."),
    }
    for _, r in hdf.iterrows():
        a = analyses.get(r["tradingsymbol"])
        if not a:
            continue
        i, v = a["info"], a["verdict"]
        _, _, comp_lines = core.comparison_for(a, slab)
        op = core.cached_opinion(a)
        ctx["holdings"].append({
            "symbol": r["tradingsymbol"], "name": r["name"], "sector_group": a["group"],
            "qty": r["quantity"], "avg_price": r["average_price"], "last_price": r["last_price"],
            "pnl_pct": round(r["pnl_pct"], 2), "weight_pct": round(r["current_value"] / tot_val * 100, 1),
            "return_1y_pct": a["rr"].get("return_1y_pct"), "risk_pct": a["rr"].get("volatility_pct"),
            "max_drawdown_pct": a["rr"].get("max_drawdown_pct"),
            "pe": i.get("trailingPE"), "pb": i.get("priceToBook"), "roe_pct": i.get("returnOnEquity"),
            "debt_to_equity": i.get("debtToEquity"), "profit_margin_pct": i.get("profitMargins"),
            "revenue_growth_pct": i.get("revenueGrowth"),
            "signal": v.action, "signal_score": v.score, "signal_summary": v.summary,
            "signal_reasons": {k: [t for _, t in p.reasons] for k, p in v.pillars.items()},
            "sentiment": {"overall": f"{a['sentiment']['label']} ({a['sentiment']['score']:+.2f})",
                          "by_source": {recommendation.SOURCE_NAMES[k]: f"{s['label']} ({s['score']:+.2f})"
                                        for k, s in a["sentiment"]["sources"].items() if s["score"] is not None}},
            "ai_analyst": {k: op[k] for k in ("action", "confidence", "summary")} if op else None,
            "final_decision": core.final_call(a),
            "key_evidence": ([f"[{it['source']}] [{it['label']}] {it['text']}" for it in a["sentiment"]["items"]
                              if it["label"] not in ("Routine", "Neutral")][:12]
                             if focus == r["tradingsymbol"] else []),
            "comparison": comp_lines,
        })
    ctx["peer_analyses"] = {k: v[:40] for k, v in core.PEER_FACTS.items()}
    return ctx


CHECK_SEP = "\x1e"   # answer | fact-check JSON | sources JSON
STEP_SEP = "\x1f"    # \x1f<step text>\x1f, interleaved before the answer text


@app.post("/api/chat")
def chat(body: dict = Body(...), source: str = Query("kite"), slab: int = Query(30), profile: str = Query("Balanced")):
    question = (body.get("question") or "").strip()
    if not question:
        raise HTTPException(400, "Empty question")
    history = [{"role": m["role"], "content": m["content"]} for m in body.get("history") or []
               if m.get("role") in ("user", "assistant")]
    try:
        ctx = _chat_context(source, slab, profile, body.get("focus") or None)
    except HTTPException as exc:  # no broker login / no holdings: the agent still answers about any stock
        ctx = {"data_source": f"no portfolio ({exc.detail})", "portfolio": {}, "holdings": [], "focus": None,
               "user_tax_slab_pct": slab, "risk_profile": profile, "tax_free_bonds": [], "strategies": [],
               "recommended_strategy": None}
    ctx["source"], ctx["slab"] = source, slab

    def gen():
        if not chatbot.is_configured():
            yield (chatbot.fallback_answer(question, ctx) if ctx["holdings"]
                   else "Add GROQ_API_KEY to .env to turn on the AI.")
            return
        from rag import agent as rag_agent
        parts, done = [], {"sources": [], "evidence_text": "", "model": None}
        for kind, val in rag_agent.run(question, history, ctx):
            if kind == "step":
                yield STEP_SEP + str(val) + STEP_SEP
            elif kind == "answer":
                parts.append(val)
                yield val
            else:
                done = val
        answer = "".join(parts)
        check = None if done.get("error") else check_text(grounding.verify(answer, done["evidence_text"] + "\n" + question))
        yield CHECK_SEP + json.dumps(check) + CHECK_SEP + json.dumps(
            clean({"sources": done["sources"], "model": done["model"], "guard": done.get("guard")}), default=str)

    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8")


@app.get("/api/chat/meta")
def chat_meta(source: str = "kite"):
    try:
        syms = _portfolio(source)["hold_syms"]
    except HTTPException:
        syms = []
    from rag.store import EMBED_MODELS
    return J({"configured": chatbot.is_configured(), "model": chatbot.active_model(), "symbols": syms,
              "specialists": sentiment.SPECIALISTS, "embedder": EMBED_MODELS[0]})


# ================================================================ static frontend (after `npm run build`)
DIST = Path(__file__).resolve().parent.parent / "web" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if path and f.is_file() else DIST / "index.html")
