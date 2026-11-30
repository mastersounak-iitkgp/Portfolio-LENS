"""End-to-end peer analysis for one NSE stock (no Streamlit here, so it is testable)."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from data import market
from data.fixed_income import MIN_DAYS

from . import peer_analysis, peer_discovery

log = logging.getLogger(__name__)


def run(symbol: str, bonds_df: pd.DataFrame | None = None, use_web: bool = True, max_peers: int = 15) -> dict:
    steps: list[str] = []
    info = market.get_info_cached(symbol)
    if not (info.get("longName") or info.get("marketCap")):
        steps.append(f"Yahoo has no company data for {symbol}")

    # LLM web search runs in parallel with the price download of the target.
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_found = pool.submit(peer_discovery.candidates, symbol, info, use_web)
        f_me = pool.submit(market.get_history, [symbol, market.BENCHMARK], "5y")
        found, me_px = f_found.result(), f_me.result()

    llm_info = found["llm"]
    if llm_info.get("mode") == "web":
        steps.append(f"AI web search ({llm_info['model']}) ran {len(llm_info['queries'])} searches")
    elif llm_info.get("mode") == "knowledge":
        steps.append(f"AI suggested peers from its own knowledge ({llm_info['model']}); web search unavailable")
    if llm_info.get("error"):
        steps.append(f"AI note: {llm_info['error']}")

    fetch = peer_discovery.shortlist_for_fetch(found, symbol)
    steps.append(f"{len(found['candidates'])} candidates found (NSE industry: {found['nse_industry'] or 'n/a'}); "
                 f"fetching fundamentals for {len(fetch)}")
    infos = market.get_infos_cached(fetch)
    infos[symbol] = info
    n_before = len(found["candidates"])
    peer_discovery.verify_uncertain(symbol, info, found, infos)
    if len(found["candidates"]) < n_before:
        steps.append(f"Business-description check removed {n_before - len(found['candidates'])} AI suggestion(s)")

    # Rough pre-filter so the 5-year price download stays small.
    pre, _ = peer_discovery.select_peers(symbol, info, found, infos, set(fetch), max_peers=max_peers + 8)
    debt = list(found["debt_etfs"])
    px = market.get_history(pre + debt, "5y")
    prices = pd.concat([me_px, px.drop(columns=[c for c in px.columns if c in me_px.columns], errors="ignore")], axis=1)
    have = {c for c in prices.columns if prices[c].dropna().shape[0] >= 120}

    peers, reasons = peer_discovery.select_peers(symbol, info, found, infos, have, max_peers=max_peers)
    good_debt = [d for d in debt if d in prices.columns and prices[d].dropna().shape[0] >= MIN_DAYS]
    steps.append(f"{len(peers)} peer stocks and {len(good_debt)} debt ETFs have enough price history")

    kinds = {symbol: "You"} | {p: "Peer stock" for p in peers} | {d: "Debt ETF" for d in good_debt}
    names = {s: v.get("name") for s, v in found["candidates"].items() if v.get("name")} | found["debt_etfs"]
    why = reasons | {d: "Exchange-traded debt fund (live NSE price)" for d in good_debt}
    bench = prices[market.BENCHMARK] if market.BENCHMARK in prices.columns else None
    table = peer_analysis.build(symbol, prices, bench, infos, kinds, names, why, bonds_df)
    if not table.empty:
        table["sources"] = table["symbol"].map(lambda s: ", ".join(found["candidates"].get(s, {}).get("sources", [])))
    return {"symbol": symbol, "info": info, "table": table, "found": found, "peers": peers,
            "prices": prices, "steps": steps, "dropped": found["dropped"]}
