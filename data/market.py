"""Market & fundamentals data (Yahoo Finance, which carries NSE prices and
company filings). Every function returns plain pandas / dict objects and never
raises on a network error — callers get empty data and show a friendly note.
"""
from __future__ import annotations

import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

BENCHMARK = "^NSEI"  # NIFTY 50

INFO_FIELDS = [
    "longName", "shortName", "sector", "industry", "marketCap", "currentPrice",
    "trailingPE", "forwardPE", "priceToBook", "bookValue", "trailingEps",
    "returnOnEquity", "returnOnAssets", "debtToEquity", "profitMargins",
    "operatingMargins", "revenueGrowth", "earningsGrowth", "dividendYield",
    "beta", "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "currentRatio", "totalDebt",
    "totalCash", "totalRevenue", "netIncomeToCommon", "longBusinessSummary",
    "targetMeanPrice", "recommendationKey", "numberOfAnalystOpinions", "website",
    "heldPercentInsiders", "heldPercentInstitutions",
    # extra ratios for full peer analysis
    "enterpriseToEbitda", "priceToSalesTrailing12Months", "pegRatio", "grossMargins",
    "ebitdaMargins", "earningsQuarterlyGrowth", "quickRatio", "freeCashflow",
    "enterpriseValue", "payoutRatio", "industryKey", "sectorKey", "previousClose",
    "currency", "financialCurrency", "ebitda",
]
# Money amounts Yahoo reports in the company's REPORTING currency (USD for e.g. Infosys), while the
# price and market cap are in INR. Mixing them gave P/S of 229 for Infosys. These are converted.
REPORTING_CCY_FIELDS = ["totalRevenue", "totalCash", "totalDebt", "freeCashflow", "netIncomeToCommon", "ebitda"]


_FX: dict[str, tuple[float, float | None]] = {}


def fx_rate(from_ccy: str, to_ccy: str = "INR") -> float | None:
    """Latest Yahoo FX close (e.g. USDINR=X), cached 6 hours. None if unavailable."""
    if from_ccy == to_ccy:
        return 1.0
    key = f"{from_ccy}{to_ccy}"
    hit = _FX.get(key)
    if hit and time.time() - hit[0] < 6 * 3600:
        return hit[1]
    import yfinance as yf
    try:
        h = yf.Ticker(f"{key}=X").history(period="5d")
        rate = float(h["Close"].dropna().iloc[-1]) if not h.empty else None
    except Exception as exc:
        log.warning("fx %s failed: %s", key, exc)
        rate = None
    _FX[key] = (time.time(), rate)
    return rate


_BSE_ONLY: dict[str, bool] = {}


def yf_symbol(symbol: str) -> str:
    """Yahoo ticker: NSE (".NS") when the stock trades on NSE, BSE (".BO") for BSE-only companies."""
    if symbol.startswith("^") or symbol.endswith((".NS", ".BO")):
        return symbol
    if symbol not in _BSE_ONLY:
        try:
            from . import exchanges
            _BSE_ONLY[symbol] = exchanges.bse_only(symbol)
        except Exception:
            _BSE_ONLY[symbol] = False
    return f"{symbol}.BO" if _BSE_ONLY[symbol] else f"{symbol}.NS"


def _clean(v):
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def get_history(symbols: list[str], period: str = "1y") -> pd.DataFrame:
    """Adjusted close prices, one column per NSE symbol (without .NS)."""
    import yfinance as yf

    tickers = [yf_symbol(s) for s in symbols]
    try:
        raw = yf.download(tickers, period=period, auto_adjust=True, progress=False, threads=True)
    except Exception as exc:
        log.warning("history download failed: %s", exc)
        return pd.DataFrame()
    if raw is None or raw.empty:
        return pd.DataFrame()
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close = close.rename(columns=lambda c: c.replace(".NS", "").replace(".BO", ""))
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.dropna(how="all", axis=1).ffill()


def get_ohlc(symbol: str, period: str = "1y") -> pd.DataFrame:
    import yfinance as yf

    try:
        df = yf.Ticker(yf_symbol(symbol)).history(period=period, auto_adjust=True)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df
    except Exception as exc:
        log.warning("ohlc failed for %s: %s", symbol, exc)
        return pd.DataFrame()


def get_info(symbol: str) -> dict:
    """Key fundamentals for one stock. Ratios are normalised so that
    percentages are plain percent numbers (12.5 means 12.5%)."""
    import yfinance as yf

    try:
        raw = yf.Ticker(yf_symbol(symbol)).info or {}
    except Exception as exc:
        log.warning("info failed for %s: %s", symbol, exc)
        raw = {}
    info = {k: _clean(raw.get(k)) for k in INFO_FIELDS}
    info["symbol"] = symbol

    # Yahoo returns these as fractions (0.12 = 12%) — convert to percent.
    for k in ("returnOnEquity", "returnOnAssets", "profitMargins", "operatingMargins",
              "revenueGrowth", "earningsGrowth", "heldPercentInsiders", "heldPercentInstitutions",
              "grossMargins", "ebitdaMargins", "earningsQuarterlyGrowth", "payoutRatio"):
        if info.get(k) is not None:
            info[k] = info[k] * 100
    # debtToEquity comes as a percent (45 = 0.45x) — convert to a ratio.
    if info.get("debtToEquity") is not None:
        info["debtToEquity"] = info["debtToEquity"] / 100
    # dividendYield: newer Yahoo responses are already percent; older are fractions.
    dy = info.get("dividendYield")
    if dy is not None and dy < 0.2:
        info["dividendYield"] = dy * 100
    _normalise_currency(info)
    _fill_roe(info)
    return info


def _fill_roe(info: dict) -> None:
    """Yahoo's summary often omits returnOnEquity for NSE stocks even though the annual
    accounts are there. Fall back to latest annual Net Income / Stockholders' Equity
    (a ratio, so the reporting currency doesn't matter). Marks `roe_source`."""
    if info.get("roe_source"):
        return
    if info.get("returnOnEquity") is not None:
        info["roe_source"] = "yahoo"
        return
    info["roe_source"] = "none"
    if not (info.get("marketCap") or info.get("longName")):
        return  # nothing came back for this symbol at all
    import yfinance as yf

    try:
        t = yf.Ticker(yf_symbol(info["symbol"]))
        inc, bs = t.income_stmt, t.balance_sheet
        ni_key = next((k for k in ("Net Income", "Net Income Common Stockholders") if k in inc.index), None)
        eq_key = next((k for k in ("Stockholders Equity", "Common Stock Equity") if k in bs.index), None)
        if not (ni_key and eq_key):
            return
        ni, eq = inc.loc[ni_key].dropna(), bs.loc[eq_key].dropna()
        if ni.empty or eq.empty or eq.iloc[0] <= 0:
            return
        info["returnOnEquity"] = float(ni.iloc[0] / eq.iloc[0] * 100)
        info["roe_source"] = "annual accounts"
    except Exception as exc:
        log.warning("ROE fallback failed for %s: %s", info.get("symbol"), exc)


def _normalise_currency(info: dict) -> None:
    """Put reporting-currency amounts into the trading currency (INR) and recompute the ratios
    Yahoo derives from them. If no FX rate is available, blank them rather than mix currencies."""
    fin, cur = info.get("financialCurrency"), info.get("currency") or "INR"
    if not fin or fin == cur:
        return
    rate = fx_rate(fin, cur)
    for k in REPORTING_CCY_FIELDS:
        if info.get(k) is not None:
            info[k] = info[k] * rate if rate else None
    mcap = info.get("marketCap")
    rev, ebitda = info.get("totalRevenue"), info.get("ebitda")
    debt, cash = info.get("totalDebt"), info.get("totalCash")
    ev = mcap + debt - cash if (mcap and debt is not None and cash is not None) else None
    info["enterpriseValue"] = ev
    info["priceToSalesTrailing12Months"] = mcap / rev if (mcap and rev) else None
    info["enterpriseToEbitda"] = ev / ebitda if (ev and ebitda and ebitda > 0) else None
    info["fx_note"] = (f"Reported in {fin}; converted at {fin}{cur} {rate:.4f} (Yahoo FX)" if rate
                       else f"Reported in {fin}; no FX rate, amounts left blank")


def get_infos(symbols: list[str], max_workers: int = 8) -> dict[str, dict]:
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return dict(zip(symbols, pool.map(get_info, symbols)))


INFO_CACHE = Path(__file__).with_name("cache") / "info_v2"  # v2: currency-normalised
INFO_TTL_S = 12 * 3600


def get_info_cached(symbol: str) -> dict:
    """get_info with a 12-hour disk cache. Empty responses are not cached."""
    path = INFO_CACHE / f"{symbol}.json"
    if path.exists() and time.time() - path.stat().st_mtime < INFO_TTL_S:
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
            if "roe_source" not in info:  # cached before the ROE fallback existed
                _fill_roe(info)
                path.write_text(json.dumps(info), encoding="utf-8")
            return info
        except Exception:
            pass
    info = get_info(symbol)
    if info.get("marketCap") or info.get("currentPrice") or info.get("longName"):
        try:
            INFO_CACHE.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(info), encoding="utf-8")
        except Exception:
            pass
    return info


def _has_data(info: dict) -> bool:
    return bool(info.get("marketCap") or info.get("trailingPE") or info.get("longName"))


def reset_yahoo_session() -> None:
    """Drop yfinance's cookie + crumb so the next call fetches fresh ones. A stale crumb is
    what produces 401 'Invalid Crumb' on every .info call until the process restarts."""
    try:
        from yfinance.data import YfData
        yd = YfData()
        with yd._cookie_lock:
            yd._crumb = None
            yd._cookie = None
    except Exception as exc:
        log.debug("yahoo session reset failed: %s", exc)


def get_infos_cached(symbols: list[str], max_workers: int = 6) -> dict[str, dict]:
    """Parallel fetch, then a slower sequential retry for anything Yahoo refused
    (it rate-limits bursts with 401 'Invalid Crumb')."""
    if not symbols:
        return {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        out = dict(zip(symbols, pool.map(get_info_cached, symbols)))
    for attempt in range(3):
        missing = [s for s, v in out.items() if not _has_data(v)]
        if not missing:
            break
        reset_yahoo_session()
        time.sleep(1.5 * (attempt + 1))
        for s in missing:
            out[s] = get_info_cached(s)
    return out


def get_financials(symbol: str) -> pd.DataFrame:
    """Yearly revenue / profit table (₹ crore), oldest year first."""
    import yfinance as yf

    try:
        t = yf.Ticker(yf_symbol(symbol))
        inc = t.income_stmt
    except Exception as exc:
        log.warning("financials failed for %s: %s", symbol, exc)
        return pd.DataFrame()
    if inc is None or inc.empty:
        return pd.DataFrame()

    def row(*names):
        for n in names:
            if n in inc.index:
                return inc.loc[n]
        return pd.Series(index=inc.columns, dtype=float)

    df = pd.DataFrame({
        "Revenue": row("Total Revenue", "Operating Revenue"),
        "Net Profit": row("Net Income", "Net Income Common Stockholders"),
        "Operating Profit": row("Operating Income", "EBIT"),
    })
    df = _to_inr(symbol, df) / 1e7  # rupees -> crore
    df.index = [pd.to_datetime(i).year for i in df.index]
    df = df.sort_index().dropna(how="all")
    return df


def _to_inr(symbol: str, df: pd.DataFrame) -> pd.DataFrame:
    """Yahoo statements are in the company's reporting currency (USD for some IT companies)."""
    fin = get_info_cached(symbol).get("financialCurrency")
    if not fin or fin == "INR":
        return df
    rate = fx_rate(fin, "INR")
    if not rate:
        return pd.DataFrame()  # better nothing than the wrong currency
    out = df * rate
    out.attrs = {"fx_note": f"Reported in {fin}; converted at {fin}INR {rate:.4f} (Yahoo FX)"}
    return out


def get_quarterly(symbol: str) -> pd.DataFrame:
    import yfinance as yf

    try:
        inc = yf.Ticker(yf_symbol(symbol)).quarterly_income_stmt
    except Exception:
        return pd.DataFrame()
    if inc is None or inc.empty:
        return pd.DataFrame()
    out = {}
    for label, names in {"Revenue": ("Total Revenue", "Operating Revenue"),
                         "Net Profit": ("Net Income", "Net Income Common Stockholders")}.items():
        for n in names:
            if n in inc.index:
                out[label] = inc.loc[n]
                break
    df = _to_inr(symbol, pd.DataFrame(out)) / 1e7
    if df.empty:
        return df
    df.index = [pd.to_datetime(i).strftime("%b %Y") for i in df.index]
    return df.iloc[::-1].dropna(how="all")
