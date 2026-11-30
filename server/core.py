"""Data loading + analysis orchestration (the non-UI half of app.py), cached in-process."""
from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import pandas as pd  # noqa: E402

import llm  # noqa: E402
from analysis import (ai_analyst, evidence, metrics, peer_compare, peer_pipeline,  # noqa: E402
                      recommendation, sentiment, strategies)
from broker import get_broker  # noqa: E402
from data import bonds as bonds_data  # noqa: E402
from data import bse, exchanges, filings, market, news, nse, social  # noqa: E402
from data.peers import peers_for  # noqa: E402

from .util import ttl_cache  # noqa: E402

BENCH = market.BENCHMARK

# Single-user, in-process state (what Streamlit kept in session_state).
AI_OPS: dict[str, tuple[tuple, dict]] = {}      # symbol -> (evidence key, opinion)
PEER_FACTS: dict[str, list[str]] = {}           # symbol -> fact lines (fed to chat)
PEER_AI: dict[tuple, dict] = {}                 # (symbol, horizon, n_facts, first fact) -> result


# ------------------------------------------------------------------ raw data
@ttl_cache(900)
def load_holdings(source: str) -> tuple[list[dict], str]:
    broker = get_broker(source)
    return [h.to_dict() | {"yf_symbol": h.yf_symbol} for h in broker.holdings()], broker.name


def _universe_ok(r) -> bool:
    prices, infos = r
    return not prices.empty and any(market._has_data(v) for v in infos.values())


@ttl_cache(1800, keep=_universe_ok)
def load_universe(symbols: tuple[str, ...]) -> tuple[pd.DataFrame, dict]:
    prices = market.get_history(list(symbols) + [BENCH], period="1y")
    # disk-cached + retried with a fresh Yahoo crumb (bare get_infos left non-portfolio stocks blank on 401)
    infos = market.get_infos_cached(list(symbols), max_workers=6)
    return prices, infos


@ttl_cache(1800, keep=lambda d: any(d.values()))
def load_news(pairs: tuple[tuple[str, str | None], ...]) -> dict[str, list[dict]]:
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = pool.map(lambda p: news.headlines(p[0], p[1]), pairs)
    return {p[0]: r for p, r in zip(pairs, results)}


@ttl_cache(6 * 3600)
def official_results(symbol: str) -> dict:
    return filings.results(symbol)


def _labelled(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if df is not None and not df.empty:
        df.attrs = df.attrs or {"source": source}
    return df


@ttl_cache(6 * 3600)
def load_financials(symbol: str):
    """(yearly, quarterly, official) — NSE-filed results where available, Yahoo Finance otherwise.
    Each frame carries its source in .attrs."""
    off = official_results(symbol)
    q = filings.quarterly_frame(off)
    y = filings.yearly_frame(off)
    if q.empty:
        q = _labelled(market.get_quarterly(symbol), "Yahoo Finance")
    if len(y) < 2:  # integrated filings only go back to 2025; use Yahoo's longer annual history
        y = _labelled(market.get_financials(symbol), "Yahoo Finance")
    return y, q, off


@ttl_cache(3600)
def load_announcements(symbol: str):
    return nse.announcements(symbol, limit=10)


@ttl_cache(3600)
def load_company_data(symbols: tuple[str, ...]) -> dict[str, dict]:
    def one(s):
        yearly, quarterly, _ = load_financials(s)
        rec = exchanges.listing(s) or {}
        fil = (nse.announcements(s, limit=10) if rec.get("nse_symbol") or not rec else [])
        fil += bse.announcements(rec.get("bse_code"), limit=10)  # filings made to BSE
        posts = social.posts(s, "NSE" if rec.get("nse_symbol") or not rec else "BSE")
        return s, {"yearly": yearly, "quarterly": quarterly, "filings": fil, "social": posts}
    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(pool.map(one, symbols))


@ttl_cache(1800)
def _sentiment(symbol: str, texts: tuple[str, ...], ev_holder: "_Holder") -> dict:
    return sentiment.analyze_all(ev_holder.value)


class _Holder:
    """Wraps an unhashable value so it can ride along a cache call without being part of the key."""
    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return 0

    def __eq__(self, other):
        return isinstance(other, _Holder)


# ------------------------------------------------------------------ per-stock analysis
def analyze(symbol: str, prices: pd.DataFrame, infos: dict, headlines: list[dict], company: dict) -> dict:
    info = infos.get(symbol, {"symbol": symbol})
    group, peers = peers_for(symbol, info.get("sector"))
    cols = [c for c in [symbol, *peers] if c in prices.columns]
    bench = prices[BENCH] if BENCH in prices.columns else None
    table = peer_compare.build_table(symbol, prices[cols], bench, infos)
    med = peer_compare.peer_medians(table, symbol)
    rr = metrics.risk_return(prices[symbol], bench) if symbol in prices.columns else {}
    bench_6m = metrics.total_return_pct(bench.iloc[-126:]) if bench is not None else None
    bench_1y = metrics.total_return_pct(bench) if bench is not None else None
    ev = evidence.collect(info, rr, bench_1y, company.get("quarterly"), company.get("yearly"),
                          headlines, company.get("filings", []), company.get("social", []))
    texts = tuple(e["text"] for e in ev)
    sent = _sentiment(symbol, texts, _Holder(ev))
    verdict = recommendation.evaluate(info, rr, med, sent, bench_6m, is_bank=(group == "Banks"))
    return {"symbol": symbol, "info": info, "group": group, "peers": peers, "table": table,
            "medians": med, "rr": rr, "sentiment": sent, "verdict": verdict, "evidence_key": texts,
            "prices": prices}


class NoHoldings(RuntimeError):
    """The connected account holds no stocks, so portfolio-level views have nothing to show."""


@ttl_cache(1800)
def portfolio(source: str) -> dict:
    """Holdings + everything computed for them. Raises on broker/market failure."""
    holdings, broker_name = load_holdings(source)
    if not holdings:
        raise NoHoldings(f"Your {broker_name} account has no stock holdings right now. "
                         "Buy a stock on Zerodha (or use the search box to analyse any NSE stock).")
    hold_syms = [h["tradingsymbol"] for h in holdings]
    universe = sorted({s for h in hold_syms for s in [h, *peers_for(h)[1]]})
    prices, infos = load_universe(tuple(universe))
    if prices.empty:
        raise RuntimeError("Market data is unreachable right now (Yahoo Finance didn't respond). Try again shortly.")
    headlines = load_news(tuple((s, infos.get(s, {}).get("longName")) for s in hold_syms))
    company = load_company_data(tuple(hold_syms))
    analyses = {s: analyze(s, prices, infos, headlines.get(s, []), company.get(s, {}))
                for s in hold_syms if s in prices.columns}
    hdf = pd.DataFrame(holdings)
    hdf["name"] = hdf["tradingsymbol"].map(lambda s: infos.get(s, {}).get("shortName") or s)
    return {"holdings": holdings, "broker": broker_name, "hold_syms": hold_syms, "prices": prices,
            "infos": infos, "analyses": analyses, "hdf": hdf}


@ttl_cache(1800, keep=lambda a: bool(a) and market._has_data(a["info"]))
def analyze_any(symbol: str) -> dict | None:
    """Analysis for a stock that is not in the portfolio. None if NSE/Yahoo don't know it."""
    _, ppeers = peers_for(symbol)
    p2, i2 = load_universe(tuple(sorted({symbol, *ppeers})))
    if symbol not in p2.columns:
        return None
    if not ppeers:
        _, ppeers = peers_for(symbol, i2.get(symbol, {}).get("sector"))
        if ppeers:
            p2, i2 = load_universe(tuple(sorted({symbol, *ppeers})))
    h2 = load_news(((symbol, i2.get(symbol, {}).get("longName")),))
    c2 = load_company_data((symbol,))
    return analyze(symbol, p2, i2, h2.get(symbol, []), c2.get(symbol, {}))


def get_analysis(symbol: str, source: str) -> tuple[dict | None, dict | None]:
    """(analysis, held position row or None)."""
    try:
        P = portfolio(source)
    except Exception:  # not logged in / no holdings: still analyse the stock on its own
        return analyze_any(symbol), None
    if symbol in P["analyses"]:
        held = P["hdf"].set_index("tradingsymbol").loc[symbol].to_dict()
        return P["analyses"][symbol], held
    return analyze_any(symbol), None


# ------------------------------------------------------------------ bonds / comparison / AI
@ttl_cache(3600)
def bonds(slab: int) -> pd.DataFrame:
    return bonds_data.load(slab)


@ttl_cache(1800)
def bonds_all(slab: int) -> pd.DataFrame:
    return bonds_data.load_all(slab)


@ttl_cache(6 * 3600)
def yahoo_quarterly(symbol: str) -> pd.DataFrame:
    return market.get_quarterly(symbol)


def crosscheck(symbol: str, off: dict) -> list[dict]:
    """Yahoo Finance quarterly figures vs the company's NSE filing, quarter by quarter."""
    yq = yahoo_quarterly(symbol)
    out = []
    if yq is None or yq.empty:
        return out
    for r in off.get("quarterly") or []:
        if r["label"] not in yq.index:
            continue
        row = {"period": r["label"], "filing": r.get("ixbrl") or r["xbrl"]}
        for key, col in (("revenue", "Revenue"), ("profit", "Net Profit")):
            nse_v, y_v = r.get(key), yq.loc[r["label"]].get(col)
            diff = (abs(y_v - nse_v) / abs(nse_v) * 100) if (nse_v and y_v == y_v and y_v is not None) else None
            row[key] = {"nse": nse_v, "yahoo": y_v if y_v == y_v else None, "diff_pct": diff}
        out.append(row)
    return out


def comparison_for(a: dict, slab: int):
    bond_df = bonds(slab)
    bond_rows = peer_compare.build_table("", pd.DataFrame(), None, {}, bond_df)
    table = pd.concat([a["table"], bond_rows], ignore_index=True)
    buckets = peer_compare.bucketize(table, a["symbol"])
    return table, buckets, peer_compare.comparison_lines(table, a["symbol"], buckets)


def cached_opinion(a: dict) -> dict | None:
    hit = AI_OPS.get(a["symbol"])
    return hit[1] if hit and hit[0] == a["evidence_key"] else None


def ai_opinion(a: dict, position: dict | None, slab: int) -> tuple[dict | None, str | None]:
    """(opinion, error). Never raises."""
    if not llm.is_configured():
        return None, "Add GROQ_API_KEY to .env to enable the AI analyst."
    op = cached_opinion(a)
    if op:
        return op, None
    try:
        _, _, comp = comparison_for(a, slab)
        op = ai_analyst.second_opinion(a["symbol"], a["info"].get("longName") or a["symbol"], position,
                                       a["verdict"], a["sentiment"], list(comp))
        AI_OPS[a["symbol"]] = (a["evidence_key"], op)
        return op, None
    except llm.LLMError as exc:
        return None, str(exc)


def final_call(a: dict) -> dict:
    op = cached_opinion(a)
    return ai_analyst.combine(a["verdict"].action, op["action"] if op else None, a["verdict"].score,
                              op.get("confidence") if op else None, op)


# ------------------------------------------------------------------ strategies
@ttl_cache(1800)
def strategy_set(source: str, slab: int):
    P = portfolio(source)
    hold_values = {r.tradingsymbol: round(r.current_value, 2) for r in P["hdf"].itertuples()}
    signals = {s: a["verdict"].action for s, a in P["analyses"].items()}
    return strategies.build(P["prices"], hold_values, {s: peers_for(s)[1] for s in hold_values},
                            P["infos"], bonds(slab), signals)


# ------------------------------------------------------------------ peers
@ttl_cache(3600)
def peer_run(symbol: str, slab: int, use_web: bool) -> dict:
    return peer_pipeline.run(symbol, bonds(slab), use_web=use_web)


def warm_sentiment() -> str:
    return sentiment.engine_name()


def groq_key_present() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))
