"""One view of the Indian equity market across both exchanges, NSE and BSE.

Every company is identified by its ISIN, so a dual-listed company (e.g. RELIANCE on NSE =
scrip 500325 on BSE) is one entry with both listings, and a BSE-only company is still found.

The app's symbol for a stock is its NSE symbol when it trades on NSE, otherwise its BSE ticker.
Prices for BSE-only stocks come from Yahoo's ".BO" feed and BSE's official bhavcopy.
"""
from __future__ import annotations

import re
import time

import pandas as pd

from . import bse, universe

_CACHE: dict = {}


def _norm_name(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    s = re.sub(r"\b(limited|ltd|the|co|company|corporation|corp|india|of|and)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def table() -> pd.DataFrame:
    """symbol, name, isin, nse_symbol, bse_code, bse_symbol, exchanges. Cached 1 hour."""
    hit = _CACHE.get("t")
    if hit and time.time() - hit[0] < 3600:
        return hit[1]
    raw = universe._fetch_csv("equity_list")
    if not raw.empty:
        raw = universe._strip(raw)
        nse = pd.DataFrame({"nse_symbol": raw["SYMBOL"], "nse_name": raw["NAME OF COMPANY"],
                            "isin": raw.get("ISIN NUMBER", pd.Series([None] * len(raw)))})
    else:
        u = universe.all_listed()
        nse = pd.DataFrame({"nse_symbol": u["symbol"], "nse_name": u["name"], "isin": None})
    b = bse.scrip_master()[["bse_code", "bse_symbol", "isin", "name"]].rename(columns={"name": "bse_name"})
    b = b[b["isin"].astype(str).str.startswith("INE")]  # Indian equity ISINs only (drops funds/ETFs/debt)
    m = nse.merge(b, on="isin", how="outer")
    m["symbol"] = m["nse_symbol"].fillna(m["bse_symbol"])
    m["name"] = m["nse_name"].fillna(m["bse_name"].str.title())
    m["exchanges"] = [("NSE" if isinstance(n, str) else "") + (" + BSE" if isinstance(c, str) else "")
                      for n, c in zip(m["nse_symbol"], m["bse_code"])]
    m["exchanges"] = m["exchanges"].str.strip(" +").replace("", None)
    m["key"] = m["name"].map(_norm_name)
    m = m.dropna(subset=["symbol"]).drop_duplicates("symbol").reset_index(drop=True)
    out = m[["symbol", "name", "isin", "nse_symbol", "bse_code", "bse_symbol", "exchanges", "key"]]
    _CACHE["t"] = (time.time(), out)
    return out


def listing(symbol: str) -> dict | None:
    """The listing record for an app symbol, NSE symbol, BSE ticker or BSE scrip code."""
    t = table()
    s = universe.normalize(symbol)
    for col in ("symbol", "nse_symbol", "bse_symbol", "bse_code"):
        hit = t[t[col].astype(str).str.upper() == s]
        if not hit.empty:
            r = hit.iloc[0].to_dict()
            return {k: (None if (isinstance(v, float) and pd.isna(v)) else v) for k, v in r.items() if k != "key"}
    return None


def resolve(query: str, limit: int = 5) -> list[dict]:
    """Find listed companies by symbol, BSE code or (part of) the company name, best match first."""
    q = str(query).strip()
    if not q:
        return []
    exact = listing(q)
    out = [exact] if exact else []
    key = _norm_name(q)
    if key:
        t = table()
        starts = t[t["key"].str.startswith(key)]
        contains = t[t["key"].str.contains(rf"\b{re.escape(key)}", regex=True) & ~t.index.isin(starts.index)]
        for _, r in pd.concat([starts, contains]).head(limit * 2).iterrows():
            d = {k: (None if (isinstance(v, float) and pd.isna(v)) else v) for k, v in r.to_dict().items() if k != "key"}
            if all(d["symbol"] != o["symbol"] for o in out):
                out.append(d)
    return out[:limit]


def bse_only(symbol: str) -> bool:
    rec = listing(symbol)
    return bool(rec and not rec.get("nse_symbol") and rec.get("bse_symbol"))
