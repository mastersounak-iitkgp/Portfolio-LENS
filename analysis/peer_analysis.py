"""Full peer analysis: every stock, debt ETF and tax-free bond on the same line.

For each instrument we compute (from real prices + Yahoo fundamentals):
  * returns over 1M / 3M / 6M / 1Y and annualised 3Y / 5Y (CAGR)
  * risk: volatility (1Y, 3Y), downside deviation, max drawdown (1Y, 3Y), beta
  * risk-adjusted: Sharpe, Sortino (1Y, 3Y), Calmar (3Y)
  * ~25 ratios across valuation, profitability, growth, financial health, size

Alternatives are then placed on a 3 x 3 risk/return grid relative to the stock
you are studying (lower / similar / higher risk × higher / similar / lower
return), with an intensity tag (slightly / much) and a reason line generated
from the numbers. No LLM writes anything in this module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics

RF = metrics.RISK_FREE_PCT
TD = metrics.TRADING_DAYS

HORIZONS = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252, "3Y": 756, "5Y": 1260}

# Grid thresholds (relative to the stock being studied)
RISK_SIMILAR = (0.90, 1.10)     # alt risk / my risk within this = "similar risk"
RISK_MUCH = (0.60, 1.40)        # beyond these = "much lower / much higher"
RETURN_SIMILAR_PTS = 4.0        # within ±4 percentage points = "similar return"
RETURN_MUCH_PTS = 15.0          # beyond ±15 points = "much higher / much lower"

RISK_CATS = ["lower", "similar", "higher"]
RETURN_CATS = ["higher", "similar", "lower"]
CELL_TITLE = {
    ("lower", "higher"): "Lower risk, higher return",
    ("similar", "higher"): "Similar risk, higher return",
    ("higher", "higher"): "Higher risk, higher return",
    ("lower", "similar"): "Lower risk, similar return",
    ("similar", "similar"): "Similar risk, similar return",
    ("higher", "similar"): "Higher risk, similar return",
    ("lower", "lower"): "Lower risk, lower return",
    ("similar", "lower"): "Similar risk, lower return",
    ("higher", "lower"): "Higher risk, lower return",
}
CELL_VERDICT = {
    ("lower", "higher"): ("better", "Strictly better on both counts — the strongest switch candidates."),
    ("similar", "higher"): ("better", "Same kind of ride, more reward."),
    ("lower", "similar"): ("better", "Same reward, calmer ride."),
    ("higher", "higher"): ("trade-off", "Paid more, but for taking more risk — only if you can stomach it."),
    ("lower", "lower"): ("trade-off", "Defensive: gives up return for a calmer ride."),
    ("similar", "similar"): ("like-for-like", "Close substitutes — compare on ratios and news."),
    ("higher", "similar"): ("worse", "More risk for the same reward."),
    ("similar", "lower"): ("worse", "Same risk, less reward."),
    ("higher", "lower"): ("worse", "Worse on both counts."),
}

# ------------------------------------------------------------------ ratio catalogue
# (column, label, higher_is_better, format, help). higher_is_better=None -> not ranked.
RATIO_GROUPS: dict[str, list[tuple]] = {
    "Returns": [
        ("ret_1m", "1M %", True, "%+.1f", "Price return, last month"),
        ("ret_3m", "3M %", True, "%+.1f", "Price return, last 3 months"),
        ("ret_6m", "6M %", True, "%+.1f", "Price return, last 6 months"),
        ("ret_1y", "1Y %", True, "%+.1f", "Price return, last year (bond rows: tax-equivalent yield)"),
        ("ret_3y", "3Y CAGR %", True, "%+.1f", "Annualised return over 3 years"),
        ("ret_5y", "5Y CAGR %", True, "%+.1f", "Annualised return over 5 years"),
    ],
    "Risk": [
        ("vol_1y", "Volatility 1Y %", False, "%.1f", "Yearly price swing (std. dev. of daily returns, annualised)"),
        ("vol_3y", "Volatility 3Y %", False, "%.1f", "Same, over 3 years"),
        ("downside_1y", "Downside dev. %", False, "%.1f", "Volatility of down days only"),
        ("mdd_1y", "Max fall 1Y %", True, "%.0f", "Worst peak-to-trough fall in the last year"),
        ("mdd_3y", "Max fall 3Y %", True, "%.0f", "Worst peak-to-trough fall in 3 years"),
        ("beta", "Beta", False, "%.2f", "Sensitivity to NIFTY 50 (1 = moves with the market)"),
    ],
    "Risk-adjusted": [
        ("sharpe_1y", "Sharpe 1Y", True, "%.2f", f"(1Y return − {RF}%) ÷ volatility"),
        ("sortino_1y", "Sortino 1Y", True, "%.2f", f"(1Y return − {RF}%) ÷ downside deviation"),
        ("sharpe_3y", "Sharpe 3Y", True, "%.2f", "Same with 3Y CAGR and 3Y volatility"),
        ("calmar_3y", "Calmar 3Y", True, "%.2f", "3Y CAGR ÷ |max fall 3Y|"),
    ],
    "Valuation": [
        ("pe", "P/E", False, "%.1f", "Price ÷ trailing earnings (loss-makers left blank)"),
        ("fwd_pe", "Fwd P/E", False, "%.1f", "Price ÷ next-year expected earnings"),
        ("pb", "P/B", False, "%.2f", "Price ÷ book value"),
        ("ev_ebitda", "EV/EBITDA", False, "%.1f", "Enterprise value ÷ EBITDA"),
        ("ps", "P/S", False, "%.2f", "Market cap ÷ yearly revenue"),
        ("peg", "PEG", False, "%.2f", "P/E ÷ earnings growth"),
        ("div_yield", "Div. yield %", True, "%.2f", "Dividend ÷ price"),
        ("fcf_yield", "FCF yield %", True, "%.1f", "Free cash flow ÷ market cap"),
    ],
    "Profitability": [
        ("roe", "ROE %", True, "%.1f", "Profit ÷ shareholders' equity"),
        ("roa", "ROA %", True, "%.1f", "Profit ÷ total assets"),
        ("gross_margin", "Gross margin %", True, "%.1f", ""),
        ("ebitda_margin", "EBITDA margin %", True, "%.1f", ""),
        ("op_margin", "Operating margin %", True, "%.1f", ""),
        ("net_margin", "Net margin %", True, "%.1f", ""),
    ],
    "Growth": [
        ("rev_growth", "Revenue growth %", True, "%+.1f", "Latest quarter vs same quarter last year"),
        ("eps_growth", "Earnings growth %", True, "%+.1f", "Latest earnings vs a year ago"),
        ("q_eps_growth", "Qtr profit growth %", True, "%+.1f", "Latest quarter net profit, year-on-year"),
    ],
    "Financial health": [
        ("de", "Debt/Equity", False, "%.2f", "Total debt ÷ equity"),
        ("current_ratio", "Current ratio", True, "%.2f", "Short-term assets ÷ short-term liabilities"),
        ("quick_ratio", "Quick ratio", True, "%.2f", "Same, excluding inventory"),
        ("net_cash_cr", "Net cash ₹ cr", None, "%.0f", "Cash − debt"),
    ],
    "Size, ownership & analysts": [
        ("mcap_cr", "Market cap ₹ cr", None, "%.0f", ""),
        ("revenue_cr", "Revenue ₹ cr", None, "%.0f", "Last 12 months"),
        ("insider_pct", "Promoter/insider %", None, "%.1f", ""),
        ("inst_pct", "Institutions %", None, "%.1f", ""),
        ("analyst_upside", "Analyst upside %", True, "%+.1f", "Mean target price vs current price"),
        ("n_analysts", "# analysts", None, "%.0f", ""),
    ],
}
ALL_METRICS = {c: (lab, hib, fmt, h, grp) for grp, rows in RATIO_GROUPS.items() for c, lab, hib, fmt, h in rows}


# ------------------------------------------------------------------ price stats
def _ret(s: pd.Series, n: int) -> float | None:
    s = s.dropna()
    if len(s) < n * 0.95 + 1:
        return None
    s = s.iloc[-(n + 1):]
    return (s.iloc[-1] / s.iloc[0] - 1) * 100


def _cagr(s: pd.Series, n: int) -> float | None:
    r = _ret(s, n)
    if r is None:
        return None
    years = n / TD
    return ((1 + r / 100) ** (1 / years) - 1) * 100


def _vol(s: pd.Series, n: int) -> float | None:
    r = s.dropna().iloc[-(n + 1):].pct_change().dropna()
    if len(r) < min(60, n * 0.8):
        return None
    return float(r.std() * np.sqrt(TD) * 100)


def _downside(s: pd.Series, n: int) -> float | None:
    r = s.dropna().iloc[-(n + 1):].pct_change().dropna()
    if len(r) < 60:
        return None
    neg = r.clip(upper=0)
    return float(np.sqrt((neg ** 2).mean()) * np.sqrt(TD) * 100)


def _mdd(s: pd.Series, n: int) -> float | None:
    s = s.dropna().iloc[-(n + 1):]
    if len(s) < min(60, n * 0.8):
        return None
    return float((s / s.cummax() - 1).min() * 100)


def _div(a, b):
    return None if a is None or b is None or not b or pd.isna(a) or pd.isna(b) else a / b


def price_stats(s: pd.Series, bench: pd.Series | None) -> dict:
    s = s.dropna()
    out = {f"ret_{k.lower()}": (_cagr(s, n) if k in ("3Y", "5Y") else _ret(s, n)) for k, n in HORIZONS.items()}
    out |= {
        "vol_1y": _vol(s, 252), "vol_3y": _vol(s, 756), "downside_1y": _downside(s, 252),
        "mdd_1y": _mdd(s, 252), "mdd_3y": _mdd(s, 756),
        "beta": metrics.beta(s.iloc[-253:], bench.iloc[-253:]) if bench is not None else None,
        "days": len(s), "last": float(s.iloc[-1]) if len(s) else None,
    }
    out["sharpe_1y"] = _div(None if out["ret_1y"] is None else out["ret_1y"] - RF, out["vol_1y"])
    out["sortino_1y"] = _div(None if out["ret_1y"] is None else out["ret_1y"] - RF, out["downside_1y"])
    out["sharpe_3y"] = _div(None if out["ret_3y"] is None else out["ret_3y"] - RF, out["vol_3y"])
    out["calmar_3y"] = _div(out["ret_3y"], abs(out["mdd_3y"]) if out["mdd_3y"] else None)
    return out


def ratio_row(info: dict) -> dict:
    g = info.get
    pe = g("trailingPE")
    mcap = g("marketCap")
    cash, debt = g("totalCash"), g("totalDebt")
    price, target = g("currentPrice") or g("previousClose"), g("targetMeanPrice")
    return {
        "pe": pe if pe and pe > 0 else None,
        "fwd_pe": g("forwardPE") if (g("forwardPE") or 0) > 0 else None,
        "pb": g("priceToBook"), "ev_ebitda": g("enterpriseToEbitda") if (g("enterpriseToEbitda") or 0) > 0 else None,
        "ps": g("priceToSalesTrailing12Months"),
        "peg": g("pegRatio") if (g("pegRatio") or 0) > 0 else None,
        "div_yield": g("dividendYield"),
        "fcf_yield": _div(g("freeCashflow"), mcap) * 100 if _div(g("freeCashflow"), mcap) is not None else None,
        "roe": g("returnOnEquity"), "roa": g("returnOnAssets"), "gross_margin": g("grossMargins"),
        "ebitda_margin": g("ebitdaMargins"), "op_margin": g("operatingMargins"), "net_margin": g("profitMargins"),
        "rev_growth": g("revenueGrowth"), "eps_growth": g("earningsGrowth"), "q_eps_growth": g("earningsQuarterlyGrowth"),
        "de": g("debtToEquity"), "current_ratio": g("currentRatio"), "quick_ratio": g("quickRatio"),
        "net_cash_cr": (cash - debt) / 1e7 if cash is not None and debt is not None else None,
        "mcap_cr": mcap / 1e7 if mcap else None, "revenue_cr": g("totalRevenue") / 1e7 if g("totalRevenue") else None,
        "insider_pct": g("heldPercentInsiders"), "inst_pct": g("heldPercentInstitutions"),
        "analyst_upside": (target / price - 1) * 100 if target and price else None,
        "n_analysts": g("numberOfAnalystOpinions"),
        "industry": g("industry"), "sector": g("sector"), "recommendation": g("recommendationKey"),
    }


# ------------------------------------------------------------------ table
def build(target: str, prices: pd.DataFrame, bench: pd.Series | None, infos: dict[str, dict],
          kinds: dict[str, str], names: dict[str, str] | None = None, why: dict[str, str] | None = None,
          bonds: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per instrument. kinds: symbol -> 'You' | 'Peer stock' | 'Debt ETF'."""
    names, why = names or {}, why or {}
    rows = []
    for sym, kind in kinds.items():
        if sym not in prices.columns:
            continue
        st = price_stats(prices[sym], bench)
        if st["ret_1y"] is None or st["vol_1y"] is None:
            continue
        info = infos.get(sym) or {}
        row = {"symbol": sym, "name": info.get("shortName") or info.get("longName") or names.get(sym) or sym,
               "kind": kind, "why": why.get(sym)} | st
        if kind != "Debt ETF":
            row |= ratio_row(info)
        rows.append(row)
    if bonds is not None and not bonds.empty:
        for _, b in bonds.iterrows():
            tey = b["tax_equivalent_yield_pct"]
            rows.append({
                "symbol": b["label"], "name": f"{b['label']} tax-free bond", "kind": "Tax-free bond",
                "why": f"{b['coupon_pct']}% coupon, YTM {b['ytm_pct']:.2f}% tax-free, {b['years_left']:.1f} yrs left",
                "ret_1y": tey, "ret_3y": tey, "ret_5y": tey, "vol_1y": b["price_volatility_pct"],
                "vol_3y": b["price_volatility_pct"], "sharpe_1y": metrics.sharpe(tey, b["price_volatility_pct"]),
                "sharpe_3y": metrics.sharpe(tey, b["price_volatility_pct"]), "ytm_pct": b["ytm_pct"],
                "duration": b["duration"], "years_left": b["years_left"], "rating": b["rating"],
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = add_ranks(df)
    return df


def add_ranks(df: pd.DataFrame) -> pd.DataFrame:
    """Percentile (0-100, 100 = best) of each ranked metric among STOCKS, and a score per group."""
    stocks = df["kind"].isin(["You", "Peer stock"])
    for col, (_, hib, *_rest) in ALL_METRICS.items():
        if hib is None or col not in df:
            continue
        s = pd.to_numeric(df.loc[stocks, col], errors="coerce")
        if s.notna().sum() < 2:
            continue
        pct = s.rank(pct=True, ascending=hib) * 100
        df.loc[stocks, f"pctl_{col}"] = pct
    for grp, rows in RATIO_GROUPS.items():
        cols = [f"pctl_{c}" for c, _, hib, *_ in rows if hib is not None and f"pctl_{c}" in df]
        if cols:
            df[f"score_{grp}"] = df[cols].mean(axis=1, skipna=True)
    score_cols = [c for c in df.columns if c.startswith("score_")]
    if score_cols:
        df["peer_score"] = df[score_cols].mean(axis=1, skipna=True)
    return df


def rank_table(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rank (1 = best) of the target among stocks for each ranked metric, with peer median and best."""
    stocks = df[df["kind"].isin(["You", "Peer stock"])].set_index("symbol")
    if target not in stocks.index:
        return pd.DataFrame()
    out = []
    for col, (lab, hib, fmt, h, grp) in ALL_METRICS.items():
        if col not in stocks:
            continue
        s = pd.to_numeric(stocks[col], errors="coerce")
        if pd.isna(s.get(target)) or s.notna().sum() < 2:
            continue
        r = s.rank(ascending=not hib if hib is not None else False, method="min")
        peers = s.drop(target).dropna()
        best_sym = (s.idxmax() if hib else s.idxmin()) if hib is not None else None
        out.append({"group": grp, "metric": lab, "col": col, "you": s[target],
                    "peer_median": peers.median() if len(peers) else None,
                    "best": s[best_sym] if best_sym else None, "best_symbol": best_sym,
                    "rank": int(r[target]) if hib is not None else None, "of": int(s.notna().sum()),
                    "higher_is_better": hib, "fmt": fmt})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ the 3 x 3 grid
def _risk_cat(ratio: float) -> tuple[str, str]:
    lo, hi = RISK_SIMILAR
    if ratio < lo:
        return "lower", "much lower risk" if ratio < RISK_MUCH[0] else "slightly lower risk"
    if ratio > hi:
        return "higher", "much higher risk" if ratio > RISK_MUCH[1] else "slightly higher risk"
    return "similar", "similar risk"


def _ret_cat(diff: float) -> tuple[str, str]:
    if diff > RETURN_SIMILAR_PTS:
        return "higher", "much higher return" if diff > RETURN_MUCH_PTS else "higher return"
    if diff < -RETURN_SIMILAR_PTS:
        return "lower", "much lower return" if diff < -RETURN_MUCH_PTS else "lower return"
    return "similar", "similar return"


def horizon_cols(horizon: str) -> tuple[str, str, str]:
    """(return col, risk col, sharpe col) for '1Y' or '3Y'."""
    return ("ret_3y", "vol_3y", "sharpe_3y") if horizon == "3Y" else ("ret_1y", "vol_1y", "sharpe_1y")


def classify(df: pd.DataFrame, target: str, horizon: str = "1Y") -> pd.DataFrame:
    """Add risk_cat, return_cat, cell, tag, d_return, risk_ratio for every alternative."""
    rc, vc, _ = horizon_cols(horizon)
    if df.empty or target not in set(df["symbol"]):
        return pd.DataFrame()
    me = df[df["symbol"] == target].iloc[0]
    if pd.isna(me.get(rc)) or pd.isna(me.get(vc)) or not me[vc]:
        return pd.DataFrame()
    alts = df[(df["symbol"] != target) & df[rc].notna() & df[vc].notna()].copy()
    alts["d_return"] = alts[rc] - me[rc]
    alts["risk_ratio"] = alts[vc] / me[vc]
    cats = alts["risk_ratio"].map(_risk_cat)
    rets = alts["d_return"].map(_ret_cat)
    alts["risk_cat"] = cats.map(lambda x: x[0])
    alts["return_cat"] = rets.map(lambda x: x[0])
    alts["tag"] = [f"{a[1]}, {b[1]}" for a, b in zip(cats, rets)]
    alts["cell"] = list(zip(alts["risk_cat"], alts["return_cat"]))
    return alts


def grid(alts: pd.DataFrame, horizon: str = "1Y", per_cell: int = 4) -> dict[tuple, pd.DataFrame]:
    """Top `per_cell` per cell. Stocks and fixed income each get a place (best 1 of fixed income
    kept even if stocks fill the cell) so every category shows both kinds when they exist."""
    _, _, sc = horizon_cols(horizon)
    out = {}
    for key in CELL_TITLE:
        d = alts[alts["cell"] == key] if not alts.empty else pd.DataFrame()
        if d.empty:
            out[key] = d
            continue
        sort_cols = [c for c in (sc, "peer_score") if c in d]
        d = d.sort_values(sort_cols, ascending=False, na_position="last")
        stocks = d[d["kind"] == "Peer stock"]
        fixed = d[d["kind"] != "Peer stock"]
        top = pd.concat([stocks.head(per_cell - (1 if len(fixed) else 0)), fixed.head(1)])
        if len(top) < per_cell:
            top = pd.concat([top, d.drop(top.index).head(per_cell - len(top))])
        out[key] = top
    return out


# ------------------------------------------------------------------ reasons (computed, no LLM)
def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and np.isnan(x)) and not pd.isna(x)


def fmt_metric(col: str, v) -> str:
    """'ROE 12.3%' / 'P/E 21.8' / 'Market cap ₹45,000 cr' — the unit sits on the number so the
    fact-checker can match it."""
    lab, _hib, fmt, *_ = ALL_METRICS[col]
    if lab.endswith(" %"):
        return f"{lab[:-2]} {fmt % v}%"
    if "₹ cr" in lab:
        return f"{lab.replace(' ₹ cr', '')} ₹{v:,.0f} cr"
    return f"{lab} {fmt % v}"


def fmt_value(col: str, v) -> str:
    """Just the value with its unit: '12.3%', '21.8', '₹45,000 cr'."""
    lab, _hib, fmt, *_ = ALL_METRICS[col]
    if lab.endswith(" %"):
        return f"{fmt % v}%"
    if "₹ cr" in lab:
        return f"₹{v:,.0f} cr"
    return fmt % v


def ratio_edges(me: pd.Series, alt: pd.Series, k: int = 3) -> tuple[list[str], list[str]]:
    """Where the alternative beats / trails the target on ratios, biggest gaps first."""
    better, worse = [], []
    for col, (lab, hib, fmt, _h, grp) in ALL_METRICS.items():
        if hib is None or grp in ("Returns", "Risk", "Risk-adjusted"):
            continue
        a, m = alt.get(col), me.get(col)
        if not (_ok(a) and _ok(m)) or a == m:
            continue
        scale = max(abs(a), abs(m), 1e-9)
        gap = abs(a - m) / scale
        if gap < 0.10:
            continue
        txt = f"{fmt_metric(col, a)} vs {fmt_value(col, m)}"
        ((better if (a > m) == hib else worse)).append((gap, txt))
    better.sort(reverse=True)
    worse.sort(reverse=True)
    return [t for _, t in better[:k]], [t for _, t in worse[:k]]


def explain(me: pd.Series, alt: pd.Series, horizon: str = "1Y") -> str:
    rc, vc, sc = horizon_cols(horizon)
    hl = "3-yr CAGR" if horizon == "3Y" else "past-year return"
    if alt["kind"] == "Tax-free bond":
        return (f"Pays {alt['ytm_pct']:.2f}% a year tax-free if held {alt['years_left']:.1f} years to maturity — "
                f"equal to {alt[rc]:.2f}% taxable at your slab, fixed in advance (vs {me['symbol']}'s {hl} "
                f"{me[rc]:+.1f}%, not guaranteed). Price risk ±{alt[vc]:.1f}% vs ±{me[vc]:.0f}% "
                f"(duration {alt['duration']:.1f}); only matters if sold early. {alt.get('rating') or ''}".strip())
    parts = [f"{hl.capitalize()} {alt[rc]:+.1f}% vs {me[rc]:+.1f}% ({alt['d_return']:+.1f} pts); "
             f"risk ±{alt[vc]:.1f}% vs ±{me[vc]:.1f}% ({(alt['risk_ratio'] - 1) * 100:+.0f}%)."]
    if _ok(alt.get(sc)) and _ok(me.get(sc)):
        parts.append(f"Return per unit of risk (Sharpe) {alt[sc]:.2f} vs {me[sc]:.2f}.")
    md = "mdd_3y" if horizon == "3Y" else "mdd_1y"
    if _ok(alt.get(md)) and _ok(me.get(md)):
        parts.append(f"Worst fall {alt[md]:.0f}% vs {me[md]:.0f}%.")
    if alt["kind"] == "Debt ETF":
        parts.append("Exchange-traded debt fund: return/risk measured from its NSE price; taxed as debt.")
        return " ".join(parts)
    b, w = ratio_edges(me, alt)
    if b:
        parts.append("Stronger on: " + "; ".join(b) + ".")
    if w:
        parts.append("Weaker on: " + "; ".join(w) + ".")
    return " ".join(parts)


def fact_lines(df: pd.DataFrame, target: str, alts: pd.DataFrame, cells: dict, horizon: str) -> list[str]:
    """Numbered plain facts handed to the LLM peer analyst (and used to fact-check it)."""
    rc, vc, sc = horizon_cols(horizon)
    me = df[df["symbol"] == target].iloc[0]
    lines = []

    def row_line(r):
        bits = [f"{r['symbol']} ({r['name']}, {r['kind']})"]
        for col in ("ret_1y", "ret_3y", "vol_1y", "sharpe_1y", "mdd_1y", "pe", "pb", "ev_ebitda", "roe",
                    "net_margin", "rev_growth", "de", "div_yield", "mcap_cr", "peer_score"):
            if col in r and _ok(r.get(col)):
                bits.append(f"peer score {r[col]:.0f}/100" if col == "peer_score" else fmt_metric(col, r[col]))
        return ", ".join(bits)

    lines.append("TARGET: " + row_line(me))
    rt = rank_table(df, target)
    if not rt.empty:
        ranked = rt[rt["rank"].notna()]
        lines.append(f"{target} ranks among {int(ranked['of'].max())} stocks: "
                     + "; ".join(f"{r.metric.replace(' %', '')} #{int(r.rank)} of {r.of} "
                                 f"(you {fmt_value(r.col, r.you)}, peer median "
                                 f"{fmt_value(r.col, r.peer_median) if _ok(r.peer_median) else 'n/a'})"
                                 for r in ranked.itertuples()))
    for key, title in CELL_TITLE.items():
        d = cells.get(key, pd.DataFrame())
        if d.empty:
            lines.append(f"[{title}] none")
            continue
        for _, a in d.iterrows():
            lines.append(f"[{title}] " + row_line(a) + f" | {a['tag']} | {explain(me, a, horizon)}")
    return lines
