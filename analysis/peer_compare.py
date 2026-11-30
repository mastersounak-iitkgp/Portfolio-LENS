"""Peer comparison: place a stock among similar companies and tax-free bonds on
a risk-vs-return map, then sort alternatives into plain-English buckets."""
from __future__ import annotations

import pandas as pd

from . import metrics

# How close counts as "similar" return, and how much extra risk is "slight".
SIMILAR_RETURN_BAND_PCT = 5.0
SLIGHTLY_MORE_RISK_FACTOR = 1.30

BUCKETS = {
    "safer_better": "Lower risk, higher return",
    "safer_similar": "Lower risk, similar return",
    "slight_risk_better": "Slightly more risk, better return",
}


def build_table(target: str, prices: pd.DataFrame, bench: pd.Series | None,
                infos: dict[str, dict], bonds: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per stock (target + peers) and optionally per tax-free bond."""
    rows = []
    for sym in prices.columns:
        rr = metrics.risk_return(prices[sym], bench)
        if rr["return_1y_pct"] is None or rr["volatility_pct"] is None:
            continue
        info = infos.get(sym, {})
        rows.append({
            "symbol": sym,
            "name": info.get("shortName") or info.get("longName") or sym,
            "kind": "You hold" if sym == target else "Peer stock",
            "return_pct": rr["return_1y_pct"],
            "risk_pct": rr["volatility_pct"],
            "max_drawdown_pct": rr["max_drawdown_pct"],
            "sharpe": rr["sharpe"],
            "pe": info.get("trailingPE"),
            "pb": info.get("priceToBook"),
            "roe_pct": info.get("returnOnEquity"),
            "debt_to_equity": info.get("debtToEquity"),
            "profit_margin_pct": info.get("profitMargins"),
            "dividend_yield_pct": info.get("dividendYield"),
            "market_cap_cr": (info.get("marketCap") or 0) / 1e7 or None,
        })
    if bonds is not None and not bonds.empty:
        for _, b in bonds.iterrows():
            rows.append({
                "symbol": b["label"], "name": f"{b['label']} tax-free bond", "kind": "Tax-free bond",
                # Compare like with like: the bond's pre-tax-equivalent yield vs a stock's pre-tax return.
                "return_pct": b["tax_equivalent_yield_pct"], "risk_pct": b["price_volatility_pct"],
                "max_drawdown_pct": None,
                "sharpe": metrics.sharpe(b["tax_equivalent_yield_pct"], b["price_volatility_pct"]),
                "ytm_pct": b["ytm_pct"], "duration": b["duration"], "years_left": b["years_left"],
                "rating": b["rating"],
            })
    return pd.DataFrame(rows)


def bucketize(table: pd.DataFrame, target: str) -> dict[str, pd.DataFrame]:
    """Split alternatives into the three 'is there something better?' buckets."""
    if table.empty or target not in set(table["symbol"]):
        return {k: pd.DataFrame() for k in BUCKETS}
    me = table[table["symbol"] == target].iloc[0]
    alts = table[table["symbol"] != target]
    r, v = me["return_pct"], me["risk_pct"]

    safer_better = alts[(alts["risk_pct"] < v) & (alts["return_pct"] > r + SIMILAR_RETURN_BAND_PCT)]
    safer_similar = alts[(alts["risk_pct"] < v * 0.9)
                         & (alts["return_pct"].sub(r).abs() <= SIMILAR_RETURN_BAND_PCT)]
    slight_risk = alts[(alts["risk_pct"] >= v) & (alts["risk_pct"] <= v * SLIGHTLY_MORE_RISK_FACTOR)
                       & (alts["return_pct"] > r + SIMILAR_RETURN_BAND_PCT)]

    return {
        "safer_better": safer_better.sort_values("sharpe", ascending=False),
        "safer_similar": safer_similar.sort_values("risk_pct"),
        "slight_risk_better": slight_risk.sort_values("return_pct", ascending=False),
    }


def peer_medians(table: pd.DataFrame, target: str) -> dict:
    peers = table[(table["kind"] == "Peer stock")]
    cols = ["pe", "pb", "roe_pct", "debt_to_equity", "profit_margin_pct", "return_pct", "risk_pct"]
    return {c: (pd.to_numeric(peers[c], errors="coerce").median() if c in peers else None) for c in cols}


# ------------------------------------------------------------------ reasoning
# Every sentence below is generated from computed numbers — no LLM involved —
# so each claim can be traced to a column in the comparison table.

def _num(x):
    return x is not None and not pd.isna(x)


def explain_alternative(me: pd.Series, alt: pd.Series) -> str:
    """One plain-English reason line comparing an alternative with the holding."""
    parts = []
    if alt["kind"] == "Tax-free bond":
        parts.append(
            f"Pays {alt['ytm_pct']:.2f}% a year tax-free if held to maturity ({alt['years_left']:.1f} years) — "
            f"the same as earning {alt['return_pct']:.2f}% in a taxable product at your slab. "
            f"That income is fixed in advance, unlike {me['symbol']}'s past-year return of {me['return_pct']:+.1f}% "
            f"which can't be relied on to repeat.")
        parts.append(f"Price risk ≈ ±{alt['risk_pct']:.1f}% a year (duration {alt['duration']:.1f}), versus "
                     f"±{me['risk_pct']:.0f}% for {me['symbol']}; it only matters if you sell before maturity.")
        if str(alt.get("rating", "")).startswith("AAA"):
            parts.append(f"Rated {alt['rating']}.")
        return " ".join(parts)

    dr, rr_ = alt["return_pct"] - me["return_pct"], alt["risk_pct"] / me["risk_pct"] if me["risk_pct"] else None
    parts.append(f"Past year {alt['return_pct']:+.1f}% vs your {me['return_pct']:+.1f}% "
                 f"({'better' if dr >= 0 else 'worse'} by {abs(dr):.1f} points).")
    if rr_ is not None:
        if rr_ < 0.9:
            parts.append(f"Calmer: swings ±{alt['risk_pct']:.0f}% a year vs ±{me['risk_pct']:.0f}% "
                         f"({(1 - rr_) * 100:.0f}% less risk).")
        elif rr_ > 1.1:
            parts.append(f"Bumpier: swings ±{alt['risk_pct']:.0f}% vs ±{me['risk_pct']:.0f}% "
                         f"({(rr_ - 1) * 100:.0f}% more risk).")
        else:
            parts.append(f"Similar risk (±{alt['risk_pct']:.0f}% vs ±{me['risk_pct']:.0f}%).")
    if _num(alt.get("max_drawdown_pct")) and _num(me.get("max_drawdown_pct")):
        parts.append(f"Worst fall {alt['max_drawdown_pct']:.0f}% vs {me['max_drawdown_pct']:.0f}%.")
    fund = []
    if _num(alt.get("roe_pct")) and _num(me.get("roe_pct")):
        fund.append(f"ROE {alt['roe_pct']:.1f}% vs {me['roe_pct']:.1f}% "
                    f"({'more' if alt['roe_pct'] > me['roe_pct'] else 'less'} profitable)")
    if _num(alt.get("pe")) and _num(me.get("pe")) and alt["pe"] > 0 and me["pe"] > 0:
        fund.append(f"P/E {alt['pe']:.1f} vs {me['pe']:.1f} ({'cheaper' if alt['pe'] < me['pe'] else 'pricier'})")
    if _num(alt.get("debt_to_equity")) and _num(me.get("debt_to_equity")):
        fund.append(f"debt/equity {alt['debt_to_equity']:.2f} vs {me['debt_to_equity']:.2f}")
    if fund:
        parts.append("Fundamentals: " + "; ".join(fund) + ".")
    return " ".join(parts)


def rank_in_group(table: pd.DataFrame, target: str) -> dict:
    """Where the holding ranks among peer STOCKS on several measures (1 = best)."""
    stocks = table[table["kind"] != "Tax-free bond"].copy()
    n = len(stocks)
    if target not in set(stocks["symbol"]) or n < 2:
        return {}
    out = {"n": n, "ranks": {}}
    for col, best_high, label in [("return_pct", True, "past-year return"), ("risk_pct", False, "lowest risk"),
                                  ("sharpe", True, "return per unit of risk"), ("roe_pct", True, "ROE"),
                                  ("pe", False, "cheapest P/E")]:
        s = pd.to_numeric(stocks.set_index("symbol")[col], errors="coerce")
        if col == "pe":
            s = s.where(s > 0)
        if pd.isna(s.get(target)):
            continue
        r = s.rank(ascending=not best_high, method="min")
        out["ranks"][label] = (int(r[target]), int(s.notna().sum()))
    return out


def comparison_lines(table: pd.DataFrame, target: str, buckets: dict | None = None, per_bucket: int = 3) -> list[str]:
    """Plain facts used by the AI analyst and the chatbot (and shown in the UI)."""
    if table.empty or target not in set(table["symbol"]):
        return []
    me = table[table["symbol"] == target].iloc[0]
    lines = [f"{target} ({me['name']}): past-year return {me['return_pct']:+.1f}%, risk ±{me['risk_pct']:.1f}%"
             + (f", ROE {me['roe_pct']:.1f}%" if _num(me.get('roe_pct')) else "")
             + (f", P/E {me['pe']:.1f}" if _num(me.get('pe')) else "")]
    rk = rank_in_group(table, target)
    if rk:
        lines.append(f"{target} ranks among {rk['n']} similar stocks: "
                     + ", ".join(f"#{a} of {b} on {k}" for k, (a, b) in rk["ranks"].items()))
    buckets = buckets if buckets is not None else bucketize(table, target)
    for key, title in BUCKETS.items():
        d = buckets.get(key, pd.DataFrame())
        if d.empty:
            lines.append(f"{title}: none found")
            continue
        picked = pd.concat([d[d["kind"] == "Peer stock"].head(per_bucket), d[d["kind"] == "Tax-free bond"].head(1)])
        for _, alt in picked.iterrows():
            who = alt["symbol"] if alt["kind"] == "Tax-free bond" else f"{alt['symbol']} ({alt['name']})"
            lines.append(f"{title} — {who}: {explain_alternative(me, alt)}")
    return lines


def switch_outcome(amount: float, me: pd.Series, alt: pd.Series) -> dict:
    """What `amount` rupees did over the past year in the holding vs the alternative,
    or (for a bond) the fixed tax-free income it pays each year."""
    if alt["kind"] == "Tax-free bond":
        return {"type": "bond", "yearly_income": amount * alt["ytm_pct"] / 100,
                "holding_change": amount * me["return_pct"] / 100}
    return {"type": "stock", "alt_change": amount * alt["return_pct"] / 100,
            "holding_change": amount * me["return_pct"] / 100}
