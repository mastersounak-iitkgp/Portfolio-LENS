"""Investment strategies: compare different ways of holding the same money.

Every number is computed from real price data and the sourced bond table.
Nothing is forecast by an AI.

HONEST TESTING (no hindsight)
  Picking "the stocks that did best last year" and then reporting last year's
  return is circular — it always looks great. So:
    * the 1-year history is split into a FORMATION period (first ~6 months) and
      a TEST period (last 126 trading days ≈ 6 months);
    * any strategy that picks stocks uses ONLY formation-period data to pick;
    * results are measured on the TEST period it never saw.
  Strategies that depend on today's signals (which use today's news/financials)
  cannot be tested this way; they are shown with forward-looking risk numbers
  only and clearly marked "not back-testable".

BOND LEG
  Tax-free bonds are modelled at their sourced yield (YTM) accruing daily.
  Their price wiggles are ignored in the test (small, see bonds.py), and their
  risk in the mix uses the duration-based estimate from bonds.py with zero
  correlation to stocks — both stated as assumptions in the UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import metrics

TEST_DAYS = 126
# Each profile is a band of acceptable yearly swing (volatility, %).
PROFILES = {
    "Conservative": {"min_vol": 0.0, "max_vol": 12.0, "desc": "I can't stomach big falls; steady income matters most."},
    "Balanced": {"min_vol": 10.0, "max_vol": 25.0, "desc": "Some ups and downs are fine for better long-term growth."},
    "Growth": {"min_vol": 18.0, "max_vol": 999.0, "desc": "I can ride big swings for the chance of higher returns."},
}


@dataclass
class Strategy:
    key: str
    name: str
    idea: str
    stock_rupees: dict[str, float]          # symbol -> ₹ amount
    bond_rupees: dict[str, float]           # bond label -> ₹ amount
    testable: bool = True
    notes: list[str] = field(default_factory=list)
    # computed
    vol_pct: float | None = None
    test_return_pct: float | None = None
    test_drawdown_pct: float | None = None
    past_year_return_pct: float | None = None
    income_per_year: float = 0.0
    largest_position_pct: float = 0.0
    n_positions: int = 0
    test_curve: pd.Series | None = None


def _bond_info(bond_df: pd.DataFrame) -> dict[str, dict]:
    return {r["label"]: {"ytm": r["ytm_pct"], "vol": r["price_volatility_pct"]} for _, r in bond_df.iterrows()}


def _evaluate(s: Strategy, prices: pd.DataFrame, bonds: dict[str, dict]) -> Strategy:
    total = sum(s.stock_rupees.values()) + sum(s.bond_rupees.values())
    if total <= 0:
        return s
    syms = [k for k in s.stock_rupees if k in prices.columns]
    s.n_positions = len(syms) + len(s.bond_rupees)
    s.largest_position_pct = max(list(s.stock_rupees.values()) + list(s.bond_rupees.values())) / total * 100
    s.income_per_year = sum(v * bonds[b]["ytm"] / 100 for b, v in s.bond_rupees.items())

    # --- forward-looking risk: covariance of the past year's daily returns
    rets = prices[syms].pct_change().dropna(how="all").fillna(0)
    w_s = np.array([s.stock_rupees[k] / total for k in syms])
    cov = rets.cov().values * metrics.TRADING_DAYS if syms else np.zeros((0, 0))
    var = float(w_s @ cov @ w_s) if syms else 0.0
    for b, v in s.bond_rupees.items():
        var += (v / total) ** 2 * (bonds[b]["vol"] / 100) ** 2   # zero correlation with stocks (assumption)
    s.vol_pct = float(np.sqrt(var) * 100)

    # --- test period (last 6 months), buy-and-hold from the start of the test
    test = prices[syms].iloc[-TEST_DAYS:] if syms else pd.DataFrame(index=prices.index[-TEST_DAYS:])
    value = pd.Series(0.0, index=test.index)
    for k in syms:
        col = test[k].ffill().bfill()
        value += s.stock_rupees[k] * col / col.iloc[0]
    days = np.arange(len(value)) / metrics.TRADING_DAYS
    for b, v in s.bond_rupees.items():
        value += v * (1 + bonds[b]["ytm"] / 100) ** days
    s.test_curve = value / total * 100
    if s.testable:
        s.test_return_pct = float(s.test_curve.iloc[-1] - 100)
        s.test_drawdown_pct = metrics.max_drawdown_pct(s.test_curve)

    # --- full past year (hindsight, for context only)
    full = pd.Series(0.0, index=prices.index)
    for k in syms:
        col = prices[k].ffill().bfill()
        full += s.stock_rupees[k] * col / col.iloc[0]
    yrs = np.arange(len(full)) / metrics.TRADING_DAYS
    for b, v in s.bond_rupees.items():
        full += v * (1 + bonds[b]["ytm"] / 100) ** yrs
    s.past_year_return_pct = float(full.iloc[-1] / total * 100 - 100)
    return s


def build(prices: pd.DataFrame, holdings_value: dict[str, float], peer_map: dict[str, list[str]],
          infos: dict[str, dict], bond_df: pd.DataFrame, signals: dict[str, str]) -> list[Strategy]:
    """holdings_value: symbol -> current ₹ value; peer_map: symbol -> its peer symbols."""
    total = sum(holdings_value.values())
    bonds = _bond_info(bond_df)
    top_bonds = list(bond_df.sort_values("tax_equivalent_yield_pct", ascending=False)["label"].head(3))
    formation = prices.iloc[:-TEST_DAYS]

    def bonds_split(amount: float) -> dict[str, float]:
        return {b: amount / len(top_bonds) for b in top_bonds} if top_bonds and amount > 0 else {}

    out: list[Strategy] = []

    out.append(Strategy("keep", "Keep as is", "Do nothing — your current stocks in their current amounts.",
                        dict(holdings_value), {}))

    # Best-in-class peer, picked on FORMATION data only (return per unit of risk).
    upgraded, swaps = {}, []
    for sym, amt in holdings_value.items():
        cands = [c for c in [sym, *peer_map.get(sym, [])] if c in formation.columns]
        best, best_sh = sym, None
        for c in cands:
            ser = formation[c].dropna()
            sh = metrics.sharpe(metrics.total_return_pct(ser), metrics.volatility_pct(ser))
            if sh is not None and (best_sh is None or sh > best_sh):
                best, best_sh = c, sh
        upgraded[best] = upgraded.get(best, 0) + amt
        if best != sym:
            swaps.append(f"{sym}→{best}")
    out.append(Strategy("upgrade", "Upgrade to best-in-class peers",
                        "Replace each stock with the company in its sector that gave the best return per unit of "
                        "risk in the 6 months BEFORE the test period.", upgraded, {},
                        notes=[f"Swaps chosen on formation data: {', '.join(swaps) or 'none — each holding was already best'}"]))

    out.append(Strategy("balanced", "Half in tax-free bonds",
                        "Keep half in your current stocks (same proportions); put half into the top-3 tax-free bonds.",
                        {k: v / 2 for k, v in holdings_value.items()}, bonds_split(total / 2)))

    out.append(Strategy("conservative", "Mostly tax-free bonds (80%)",
                        "Keep 20% in your current stocks; put 80% into the top-3 tax-free bonds.",
                        {k: v * 0.2 for k, v in holdings_value.items()}, bonds_split(total * 0.8)))

    # Sector leaders: largest company (by market cap) in each sector you already own.
    leaders = {}
    for sym in holdings_value:
        cands = [c for c in [sym, *peer_map.get(sym, [])] if c in prices.columns]
        caps = {c: (infos.get(c, {}).get("marketCap") or 0) for c in cands}
        lead = max(caps, key=caps.get) if caps else sym
        leaders[lead] = 0
    for lead in leaders:
        leaders[lead] = total / len(leaders)
    out.append(Strategy("leaders", "Sector leaders, equal weight",
                        "Same sectors you own, but hold the biggest company in each, equal amounts.",
                        leaders, {}, notes=["Leader = largest market cap today (size changes slowly, small hindsight)."]))

    # Follow today's signals: move SELL-rated stocks into bonds (not back-testable).
    sells = [k for k in holdings_value if signals.get(k) == "SELL"]
    if sells:
        moved = sum(holdings_value[k] for k in sells)
        out.append(Strategy("trim", "Exit SELL-rated stocks into bonds",
                            f"Sell {', '.join(sells)} (rated SELL today) and put that money into the top-3 tax-free bonds.",
                            {k: v for k, v in holdings_value.items() if k not in sells}, bonds_split(moved),
                            testable=False,
                            notes=["Uses today's signals, which use today's news and results — testing it on past "
                                   "prices would be hindsight, so no test result is shown."]))

    return [_evaluate(s, prices, bonds) for s in out]


def recommend(strats: list[Strategy], profile: str) -> tuple[Strategy, list[str]]:
    """Pick the strategy for a risk profile and explain why — every reason is a computed number."""
    lo, cap = PROFILES[profile]["min_vol"], PROFILES[profile]["max_vol"]
    keep = next(s for s in strats if s.key == "keep")
    with_vol = [s for s in strats if s.vol_pct is not None]
    reasons = []
    # 1) strategies whose risk sits inside the profile's band; 2) else anything under the cap
    in_band = [s for s in with_vol if lo <= s.vol_pct <= cap]
    under_cap = [s for s in with_vol if s.vol_pct <= cap]
    eligible = in_band or under_cap
    if not eligible:
        best = min(with_vol, key=lambda s: s.vol_pct)
        reasons.append(f"No strategy keeps yearly swings under ±{cap:.0f}%; this is the calmest (±{best.vol_pct:.0f}%).")
        return best, reasons
    # Only strategies with an honest (out-of-sample) test result can win on performance.
    testable = [s for s in eligible if s.test_return_pct is not None]
    pool = testable or eligible
    best = max(pool, key=lambda s: (s.test_return_pct if s.test_return_pct is not None else -1e9, -s.vol_pct))
    band = f"±{lo:.0f}–{cap:.0f}%" if cap < 999 else f"above ±{lo:.0f}%"
    reasons.append(f"Matches your **{profile}** risk band ({band} a year): expected swing ±{best.vol_pct:.0f}%."
                   + ("" if best in in_band else " (Nothing fell inside the band, so this is the best option under the limit.)"))
    others = [s for s in pool if s is not best]
    if others and best.test_return_pct is not None:
        reasons.append("Best 6-month test result among the options in this band"
                       + f" ({', '.join(f'{s.name}: {s.test_return_pct:+.1f}%' for s in others)}).")
    if best.test_return_pct is not None:
        reasons.append(f"In the 6-month test it returned {best.test_return_pct:+.1f}% "
                       f"vs {keep.test_return_pct:+.1f}% for keeping things as they are"
                       + (f", with a worst dip of {best.test_drawdown_pct:.1f}% vs {keep.test_drawdown_pct:.1f}%."
                          if best.test_drawdown_pct is not None else "."))
    if best.income_per_year:
        reasons.append(f"Its tax-free bonds return about ₹{best.income_per_year:,.0f} a year at today's yield to maturity, "
                       "locked in if held to maturity and independent of the stock market.")
    if best.key != "keep" and keep.vol_pct and abs(keep.vol_pct - best.vol_pct) >= 1:
        reasons.append(f"Risk {'falls' if best.vol_pct < keep.vol_pct else 'rises'} from ±{keep.vol_pct:.0f}% "
                       f"to ±{best.vol_pct:.0f}% a year compared with keeping things as they are.")
    if best.notes:
        reasons += [f"Note: {n}" for n in best.notes]
    reasons.append("Caveat: one 6-month test period is a sanity check, not a guarantee.")
    return best, reasons
