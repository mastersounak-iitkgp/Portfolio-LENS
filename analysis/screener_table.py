"""Full-universe stock table for the screener page.

One row per stock with everything the table, filters and the expanded detail
panel need. Built once per universe (slow: one Yahoo info call per stock plus
one bulk price download), then filtered/sorted/paged in the browser.

Market-cap buckets follow SEBI's rank rule (1-100 large, 101-250 mid, 251-500
small, rest micro), ranked by market cap within the loaded universe. The NSE
Total Market index is roughly the top ~750 listed companies, so the ranks are a
close approximation of the official AMFI list.
"""
from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import pandas as pd

from data import market

from .peer_analysis import add_ranks, price_stats, ratio_row

log = logging.getLogger(__name__)
CHUNK = 30


def _bucket(rank: float) -> str | None:
    if pd.isna(rank):
        return None
    return "Large" if rank <= 100 else "Mid" if rank <= 250 else "Small" if rank <= 500 else "Micro"


def _ohlcv(symbols: list[str], period: str = "3y") -> dict[str, pd.DataFrame]:
    """Raw (unadjusted) OHLCV + Adj Close, one frame per field, columns = bare symbols."""
    import yfinance as yf

    tickers = [market.yf_symbol(s) for s in symbols]
    raw = yf.download(tickers, period=period, auto_adjust=False, progress=False, threads=True)
    if raw is None or raw.empty:
        return {}
    out = {}
    for f in ("Open", "High", "Low", "Close", "Adj Close", "Volume"):
        if f not in raw.columns.get_level_values(0):
            continue
        d = raw[f]
        if isinstance(d, pd.Series):
            d = d.to_frame(tickers[0])
        d = d.rename(columns=lambda c: c.replace(".NS", "").replace(".BO", ""))
        d.index = pd.to_datetime(d.index).tz_localize(None)
        out[f] = d
    return out


def _snapshot(px: dict[str, pd.DataFrame], s: str) -> dict:
    def col(f):
        d = px.get(f)
        return d[s].dropna() if d is not None and s in d.columns else pd.Series(dtype=float)

    c = col("Close")
    if c.empty:
        return {}
    last_day = c.index[-1]

    def on_last(f):
        v = col(f)
        return float(v.loc[last_day]) if last_day in v.index else None

    yr_hi, yr_lo = col("High").iloc[-252:], col("Low").iloc[-252:]
    prev = float(c.iloc[-2]) if len(c) > 1 else None
    last = float(c.iloc[-1])
    return {
        "last": last, "prev_close": prev,
        "chg": last - prev if prev else None,
        "chg_pct": (last / prev - 1) * 100 if prev else None,
        "open": on_last("Open"), "high": on_last("High"), "low": on_last("Low"),
        "volume": on_last("Volume"),
        "w52_high": float(yr_hi.max()) if not yr_hi.empty else None,
        "w52_low": float(yr_lo.min()) if not yr_lo.empty else None,
        "last_date": last_day.strftime("%Y-%m-%d"),
        "listed_days": int(len(c)),
    }


def build_table(universe: pd.DataFrame, progress: Callable[[int, int, str], None] | None = None) -> pd.DataFrame:
    """universe: rows from data.universe.index_universe() (symbol, name, industry, index, isin)."""
    progress = progress or (lambda *_: None)
    syms = list(universe["symbol"])
    n = len(syms)

    infos: dict[str, dict] = {}
    for i in range(0, n, CHUNK):
        infos |= market.get_infos_cached(syms[i:i + CHUNK])
        progress(min(i + CHUNK, n), n, "fundamentals")

    progress(n, n, "prices")
    px = _ohlcv(syms + [market.BENCHMARK])
    adj = px.get("Adj Close", pd.DataFrame())
    bench = adj[market.BENCHMARK.replace(".NS", "")] if market.BENCHMARK in adj.columns else None

    meta = universe.set_index("symbol")
    rows = []
    for s in syms:
        info = infos.get(s) or {}
        snap = _snapshot(px, s)
        stats = price_stats(adj[s], bench) if s in adj.columns and adj[s].notna().sum() > 30 else {}
        m = meta.loc[s]
        fcf = info.get("freeCashflow")
        row = ratio_row(info) | {
            "symbol": s,
            "name": info.get("longName") or info.get("shortName") or m.get("name") or s,
            "isin": m.get("isin"),
            "sector": m.get("industry"),                # NSE industry classification (22 groups)
            "industry": info.get("industry"),           # Yahoo's finer industry
            "index": m.get("index"),
            "kind": "Peer stock",
            "roe_source": info.get("roe_source"),
            "fcf_cr": fcf / 1e7 if fcf is not None else None,
        } | snap | {k: stats.get(k) for k in
                                      ("ret_1m", "ret_6m", "ret_1y", "ret_3y", "vol_1y", "sharpe_1y", "mdd_1y")}
        if row.get("last") is None:
            row["last"] = info.get("currentPrice") or info.get("previousClose")
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Overall score (percentile mix across return/risk/valuation/quality groups) where data allows.
    try:
        df = add_ranks(df)
    except Exception as exc:  # scoring is a nice-to-have; never block the table
        log.warning("screener scoring failed: %s", exc)
    df["mcap_rank"] = df["mcap_cr"].rank(ascending=False, method="first")
    df["cap"] = df["mcap_rank"].map(_bucket)
    df["from_52w_high"] = (df["last"] / df["w52_high"] - 1) * 100
    df["from_52w_low"] = (df["last"] / df["w52_low"] - 1) * 100
    return df.replace([np.inf, -np.inf], np.nan)


# Columns sent to the browser (keeps the payload ~0.5 MB for 750 stocks).
COLUMNS = [
    "symbol", "name", "isin", "sector", "industry", "cap", "mcap_rank",
    "last", "prev_close", "chg", "chg_pct", "open", "high", "low", "volume", "w52_high", "w52_low",
    "from_52w_high", "from_52w_low", "last_date", "listed_days",
    "mcap_cr", "pe", "pb", "ev_ebitda", "roe", "roe_source", "de", "div_yield", "fcf_cr",
    "net_margin", "rev_growth", "eps_growth", "analyst_upside",
    "ret_1m", "ret_6m", "ret_1y", "ret_3y", "vol_1y", "sharpe_1y", "mdd_1y", "peer_score",
]
