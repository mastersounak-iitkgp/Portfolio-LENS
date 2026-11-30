"""The NSE stock universe, from NSE's own published lists.

* NIFTY Total Market (~750 stocks, with NSE's industry classification) is the
  base universe for peer discovery and the screener.
* EQUITY_L (every NSE-listed equity, ~2,000+) is used to validate any symbol
  an LLM or a user types, and to search companies by name.

Both are downloaded from nsearchives.nseindia.com and cached on disk for a day.
If NSE can't be reached, the last cached copy is used, so the app keeps working
offline once it has run successfully once.
"""
from __future__ import annotations

import io
import logging
import time
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

CACHE = Path(__file__).with_name("cache")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "text/csv,*/*"}
ARCHIVE = "https://nsearchives.nseindia.com/content"
SOURCES = {
    "total_market": f"{ARCHIVE}/indices/ind_niftytotalmarket_list.csv",
    "nifty500": f"{ARCHIVE}/indices/ind_nifty500list.csv",
    "microcap250": f"{ARCHIVE}/indices/ind_niftymicrocap250_list.csv",
    "equity_list": f"{ARCHIVE}/equities/EQUITY_L.csv",
}
MAX_AGE_S = 24 * 3600


def _fetch_csv(key: str) -> pd.DataFrame:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{key}.csv"
    fresh = path.exists() and time.time() - path.stat().st_mtime < MAX_AGE_S
    if not fresh:
        try:
            r = requests.get(SOURCES[key], headers=HEADERS, timeout=15)
            r.raise_for_status()
            df = pd.read_csv(io.BytesIO(r.content))
            if len(df) > 10:
                path.write_bytes(r.content)
                return df
        except Exception as exc:
            log.warning("NSE list %s unavailable (%s); using cached copy if any", key, exc)
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def _strip(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    return df


def index_universe() -> pd.DataFrame:
    """symbol, name, industry (NSE classification), index — union of NSE index lists."""
    frames = []
    for key in ("total_market", "nifty500", "microcap250"):
        df = _fetch_csv(key)
        if df.empty:
            continue
        df = _strip(df)
        frames.append(pd.DataFrame({"symbol": df["Symbol"], "name": df["Company Name"],
                                    "industry": df["Industry"], "index": key,
                                    "isin": df["ISIN Code"] if "ISIN Code" in df else None}))
    if not frames:
        return pd.DataFrame(columns=["symbol", "name", "industry", "index", "isin"])
    allrows = pd.concat(frames)
    # NSE pads index files with placeholder rows (e.g. DUMMYHEG) that aren't real stocks.
    allrows = allrows[~allrows["symbol"].astype(str).str.upper().str.startswith("DUMMY")]
    # A stock can be in several lists (e.g. NIFTY 500 AND Total Market): keep every membership.
    member = allrows.groupby("symbol")["index"].agg(lambda x: ",".join(sorted(set(x))))
    out = allrows.drop_duplicates("symbol").drop(columns="index").set_index("symbol")
    out["index"] = member
    return out.reset_index()


def in_scope(df: pd.DataFrame, indices: tuple[str, ...]) -> pd.Series:
    """Rows that belong to ANY of the given index lists."""
    return df["index"].fillna("").map(lambda m: any(i in m.split(",") for i in indices))


def all_listed() -> pd.DataFrame:
    """Every NSE equity: symbol, name. Falls back to the index universe."""
    df = _fetch_csv("equity_list")
    if df.empty:
        return index_universe()[["symbol", "name"]]
    df = _strip(df)
    out = pd.DataFrame({"symbol": df["SYMBOL"], "name": df["NAME OF COMPANY"]})
    if "SERIES" in df.columns:
        out = out[df["SERIES"].isin(["EQ", "BE", "BZ", "SM", "ST"])]
    return out.drop_duplicates("symbol").reset_index(drop=True)


def is_listed(symbol: str) -> bool:
    lst = all_listed()
    return lst.empty or symbol in set(lst["symbol"])


def industry_of(symbol: str) -> str | None:
    u = index_universe()
    hit = u[u["symbol"] == symbol]
    return None if hit.empty else hit.iloc[0]["industry"]


def same_industry(symbol: str, industry: str | None = None) -> list[str]:
    u = index_universe()
    industry = industry or industry_of(symbol)
    if not industry:
        return []
    return [s for s in u[u["industry"] == industry]["symbol"] if s != symbol]


def industries() -> list[str]:
    u = index_universe()
    return sorted(u["industry"].dropna().unique()) if not u.empty else []


def normalize(symbol: str) -> str:
    s = str(symbol).strip().upper()
    for suf in (".NS", ".BO", "NSE:", "BSE:"):
        s = s.replace(suf, "")
    return s.strip()
