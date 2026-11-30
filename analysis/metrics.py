"""Risk / return maths on a price series. All percentages are plain percent."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
RISK_FREE_PCT = 6.5  # ~ 1-year Indian govt bond yield; used for Sharpe ratio


def total_return_pct(s: pd.Series) -> float | None:
    s = s.dropna()
    if len(s) < 2:
        return None
    return (s.iloc[-1] / s.iloc[0] - 1) * 100


def volatility_pct(s: pd.Series) -> float | None:
    r = s.dropna().pct_change().dropna()
    if len(r) < 20:
        return None
    return float(r.std() * np.sqrt(TRADING_DAYS) * 100)


def max_drawdown_pct(s: pd.Series) -> float | None:
    s = s.dropna()
    if s.empty:
        return None
    return float((s / s.cummax() - 1).min() * 100)


def beta(s: pd.Series, bench: pd.Series) -> float | None:
    df = pd.concat([s, bench], axis=1).dropna().pct_change().dropna()
    if len(df) < 20 or df.iloc[:, 1].var() == 0:
        return None
    return float(df.iloc[:, 0].cov(df.iloc[:, 1]) / df.iloc[:, 1].var())


def sharpe(ret_pct: float | None, vol_pct: float | None) -> float | None:
    if ret_pct is None or not vol_pct:
        return None
    return (ret_pct - RISK_FREE_PCT) / vol_pct


def rsi(s: pd.Series, period: int = 14) -> float | None:
    s = s.dropna()
    if len(s) <= period:
        return None
    delta = s.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    val = 100 - 100 / (1 + rs.iloc[-1])
    return float(val) if pd.notna(val) else 100.0


def risk_return(s: pd.Series, bench: pd.Series | None = None) -> dict:
    s = s.dropna()
    ret = total_return_pct(s)
    vol = volatility_pct(s)
    out = {
        "return_1y_pct": ret,
        "return_6m_pct": total_return_pct(s.iloc[-126:]) if len(s) > 126 else ret,
        "return_1m_pct": total_return_pct(s.iloc[-21:]) if len(s) > 21 else None,
        "volatility_pct": vol,
        "max_drawdown_pct": max_drawdown_pct(s),
        "sharpe": sharpe(ret, vol),
        "beta": beta(s, bench) if bench is not None else None,
        "rsi": rsi(s),
        "dma50": float(s.iloc[-50:].mean()) if len(s) >= 50 else None,
        "dma200": float(s.iloc[-200:].mean()) if len(s) >= 200 else None,
        "last": float(s.iloc[-1]) if len(s) else None,
    }
    return out


def risk_label(vol_pct: float | None) -> str:
    if vol_pct is None:
        return "Unknown"
    if vol_pct < 20:
        return "Low"
    if vol_pct < 35:
        return "Moderate"
    if vol_pct < 50:
        return "High"
    return "Very high"
