"""Tax-free bonds (interest exempt under Sec 10(15)(iv)(h) of the Income-tax Act), live from NSE.

DATA PROVENANCE — every input is published by NSE; nothing is typed in by hand:
  * WHICH bonds are tax-free: only securities whose official NSE instrument name (daily CM
    bhavcopy, `FinInstrmNm`) states "TAX FREE"/"TAXFREE"/"TF". Issuer names are never used
    to guess, so a genuine tax-free bond whose NSE name omits the words is left out.
  * Issuer, coupon (IP RATE), face value, redemption date: NSE debt security master (DEBT.csv).
  * Price: NSE live bond quotes (capital-market segment) when the bond traded today,
    otherwise the latest official bhavcopy close (its date is shown).
  * Rating: only where NSE's live feed states it.

CALCULATED (standard bond maths, assumptions stated in the UI):
  * NSE quotes these bonds cum-interest ("dirty"): on the ex-interest date the price falls by
    about one coupon. Verified on NSE closes (e.g. 876HUDCO28 fell ₹1,144.02 → ₹1,051.37 on
    01-Oct-2026 against an ₹87.60 coupon). So the last traded price is the full amount paid.
  * The ex-interest date is DETECTED from that drop in 13 months of official closes; coupons
    are then assumed annual on that date, with a pro-rata final coupon at maturity. If no drop
    can be found, or the next ex-date is too close to call, the yield is NOT computed.
  * Yield to maturity = internal rate of return of the remaining cash flows at that price.
  * tax-equivalent yield = YTM / (1 − tax slab);  modified duration;  price risk =
    duration × an assumed yearly move in market yields (BOND_YIELD_MOVE_PP).
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from . import nse_archive as nse

log = logging.getLogger(__name__)

BOND_YIELD_MOVE_PP = 0.75          # assumption for price risk (stated in the UI)
TAX_FREE_NAME = re.compile(r"TAX\s*-?\s*FREE|TAXFREE|\bTF\b", re.I)
HISTORY_DAYS = 400                 # calendar days of bhavcopy history used for ex-date detection
EX_DATE_GUARD_DAYS = 12            # don't price a bond whose next ex-date is this close (ambiguous)
MAX_PRICE_AGE_DAYS = 21            # older last trade = stale price, no yield
MIN_DAYS_TRADED = 3                # in the last 20 trading days, to enter the comparison set
SETTLEMENT_LAG_DAYS = 1            # T+1


# ------------------------------------------------------------------ maths
def tax_equivalent_yield(tax_free_yield_pct: float, tax_slab_pct: float) -> float:
    """What a fully-taxable investment must earn to match this tax-free yield."""
    return tax_free_yield_pct / (1 - tax_slab_pct / 100)


def _years(d0: date, d1: date) -> float:
    return (d1 - d0).days / 365.0


def irr(price: float, flows: list[tuple[date, float]], settle: date) -> float | None:
    """Annual-compounded yield (%) that discounts `flows` to `price` at `settle`."""
    if price <= 0 or not flows:
        return None

    def pv(y):
        return sum(cf / (1 + y) ** _years(settle, d) for d, cf in flows)

    lo, hi = -0.9, 2.0
    if (pv(lo) - price) * (pv(hi) - price) > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        if pv(mid) > price:
            lo = mid
        else:
            hi = mid
    return mid * 100


def modified_duration(flows: list[tuple[date, float]], settle: date, ytm_pct: float) -> float:
    y = ytm_pct / 100
    pvs = [(_years(settle, d), cf / (1 + y) ** _years(settle, d)) for d, cf in flows]
    price = sum(p for _, p in pvs)
    return 0.0 if price <= 0 else sum(t * p for t, p in pvs) / price / (1 + y)


def _add_years(d: date, n: int) -> date:
    try:
        return d.replace(year=d.year + n)
    except ValueError:  # 29-Feb
        return d.replace(year=d.year + n, day=28)


def cash_flows(coupon_pct: float, face: float, maturity: date, next_coupon: date) -> list[tuple[date, float]]:
    """Annual coupons from `next_coupon` until maturity; final coupon pro-rata, paid with principal."""
    c = coupon_pct / 100 * face
    flows, d = [], next_coupon
    while d < maturity:
        flows.append((d, c))
        d = _add_years(d, 1)
    prev = flows[-1][0] if flows else _add_years(next_coupon, -1)
    flows.append((maturity, face + c * (maturity - prev).days / 365))
    return flows


# ------------------------------------------------------------------ ex-interest date detection
def detect_ex_date(px: pd.Series, coupon_amt: float) -> dict:
    """Find the most recent cum→ex price drop of about one coupon in a dirty-price series.

    px: official closes indexed by trade date (irregular for illiquid bonds).
    Returns {ex_date, window_days, drop, ratio, status}. status 'ok' or a reason.
    """
    px = px.dropna()
    px = px[px > 0]
    if len(px) < 6 or coupon_amt <= 0:
        return {"status": "too few trades in 13 months to locate the interest date"}
    idx, vals = list(px.index), px.values
    cands, halves = [], []
    for i in range(1, len(vals)):
        gap = (idx[i] - idx[i - 1]).days
        if gap > 30:
            continue
        # Levels before vs after (median of up to 5 trades within 30 days), robust to odd trades.
        before = [v for d, v in zip(idx[max(0, i - 5):i], vals[max(0, i - 5):i]) if (idx[i - 1] - d).days <= 30]
        after = [v for d, v in zip(idx[i:i + 5], vals[i:i + 5]) if (d - idx[i]).days <= 30]
        if len(before) < 3 or len(after) < 3:
            continue
        ratio = (float(np.median(before)) - float(np.median(after))) / coupon_amt
        if 0.6 <= ratio <= 1.5:
            cands.append((idx[i], ratio, gap, idx[i - 1]))
        elif 0.3 <= ratio < 0.6:
            halves.append(idx[i])
    if not cands:
        if halves:
            return {"status": "price drop matches half a coupon (semi-annual interest?)"}
        return {"status": "no clear ex-interest price drop in 13 months of NSE closes"}
    # Group neighbouring candidates (one drop shows up at a few adjacent splits) and keep the
    # strongest split of the MOST RECENT drop.
    latest = max(c[0] for c in cands)
    cluster = [c for c in cands if (latest - c[0]).days <= 30]
    when, ratio, gap, prev = max(cluster, key=lambda c: c[1])
    clusters = sorted({c[0] for c in cands if (latest - c[0]).days > 60})
    if clusters and not any(300 <= (when - d).days <= 430 for d in clusters):
        return {"status": "price drops are not a year apart — coupon schedule unclear"}
    return {"status": "ok", "ex_date": when.date(), "window_days": gap, "drop": ratio * coupon_amt,
            "ratio": ratio, "prev_trade": prev.date()}


# ------------------------------------------------------------------ loading
def _short(symbol: str) -> str:
    m = re.match(r"^\d+([A-Z&]+?)\d{2}", symbol)
    return m.group(1) if m else symbol


def _num(x) -> float | None:
    try:
        v = float(str(x).replace(",", ""))
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_all(tax_slab_pct: float = 30.0, today: date | None = None) -> pd.DataFrame:
    """Every NSE-listed bond whose official name says tax-free, with live price, computed yield
    (or the reason it couldn't be computed) and citations. Empty if NSE data is unavailable."""
    today = today or date.today()
    hist = nse.bhavcopy_history(HISTORY_DAYS, "N")
    master = nse.debt_master()
    if hist.empty or master.empty:
        return pd.DataFrame()
    last_day = hist["TradDt"].max()
    tf = hist[hist["FinInstrmNm"].fillna("").str.contains(TAX_FREE_NAME)]
    if tf.empty:
        return pd.DataFrame()
    live, live_ts = nse.live_bonds()
    live_by = {(r["symbol"], r["series"]): r for _, r in live.iterrows()} if not live.empty else {}
    live_dt = datetime.strptime(live_ts, "%d-%b-%Y %H:%M:%S") if live_ts else None
    m_by = {(r["SYMBOL"], r["SERIES"]): r for _, r in master.iterrows()}
    recent_days = sorted(hist["TradDt"].unique())[-20:]

    rows = []
    for (sym, ser), g in tf.groupby(["TckrSymb", "SctySrs"]):
        g = g.sort_values("TradDt")
        m = m_by.get((sym, ser))
        name = g["FinInstrmNm"].iloc[-1]
        isin = g["ISIN"].iloc[-1]
        base = {"symbol": sym, "series": ser, "isin": isin, "nse_name": name,
                "days_traded_20": int(g["TradDt"].isin(recent_days).sum()),
                "value_traded_20_cr": float(g.loc[g["TradDt"].isin(recent_days), "TtlTrfVal"].sum()) / 1e7}
        if m is None:
            rows.append(base | {"issuer": "", "status": "matured or no longer in NSE debt master"})
            continue
        coupon, face = _num(m.get("IP RATE")), _num(m.get("FACE VALUE"))
        try:
            maturity = datetime.strptime(m.get("REDEMPTION DATE", ""), "%d-%b-%Y").date()
        except ValueError:
            maturity = None
        base |= {"issuer": m.get("NAME OF COMPANY", ""), "issuer_short": _short(sym), "coupon_pct": coupon,
                 "face_value": face, "maturity": maturity}
        if not (coupon and face and maturity) or maturity <= today:
            rows.append(base | {"status": "coupon / face value / maturity missing or matured"})
            continue

        # price: live NSE quote if it traded in the live session, else the last official close
        lv = live_by.get((sym, ser))
        ltp = _num(lv.get("ltP")) if lv is not None else None
        qty = _num(lv.get("qtycsv")) if lv is not None else None
        if ltp and qty and live_dt:
            price, price_date, price_src = ltp, live_dt.date(), f"NSE live quote ({live_ts})"
        else:
            price = float(g["ClsPric"].iloc[-1])
            price_date = g["TradDt"].iloc[-1].date()
            price_src = f"NSE bhavcopy close {price_date:%d-%b-%Y}"
        rating = None
        if lv is not None and lv.get("credit_rating"):
            rating = f"{lv.get('credit_rating')}" + (f" ({lv.get('rating_agency')})" if lv.get("rating_agency") else "")
        base |= {"price": price, "price_date": price_date, "price_source": price_src, "rating": rating,
                 "years_left": round(_years(today, maturity), 2), "label": f"{_short(sym)} {coupon:.2f}% {maturity.year}"}

        if (today - price_date).days > MAX_PRICE_AGE_DAYS:
            rows.append(base | {"status": f"last trade {price_date:%d-%b-%Y} is too old to price"})
            continue
        ex = detect_ex_date(g.set_index("TradDt")["ClsPric"], coupon / 100 * face)
        if ex["status"] != "ok":
            rows.append(base | {"status": ex["status"]})
            continue
        next_ex = _add_years(ex["ex_date"], 1)
        if next_ex <= today:
            # A coupon should have been paid since the last drop we saw, but the price never fell.
            rows.append(base | {"ex_date_last": ex["ex_date"],
                                "status": f"expected interest date ~{next_ex:%d-%b-%Y} passed with no price drop in NSE closes"})
            continue
        if (next_ex - today).days <= EX_DATE_GUARD_DAYS + ex["window_days"]:
            rows.append(base | {"ex_date_last": ex["ex_date"],
                                "status": f"next ex-interest date (~{next_ex:%d-%b-%Y}) too close to price reliably"})
            continue
        settle = today + timedelta(days=SETTLEMENT_LAG_DAYS)
        flows = cash_flows(coupon, face, maturity, next_ex)
        ytm = irr(price, flows, settle)
        if ytm is None:
            rows.append(base | {"status": "yield did not solve for this price"})
            continue
        # The coupon date is only located to within a few weeks (illiquid trading, record vs payment
        # date). If the yield moves materially when that date shifts ±45 days — as it does for bonds
        # close to maturity — it is not reliable enough to publish.
        alts = [irr(price, cash_flows(coupon, face, maturity, next_ex + timedelta(days=sh)), settle)
                for sh in (-45, 45) if next_ex + timedelta(days=sh) > today + timedelta(days=EX_DATE_GUARD_DAYS)]
        alts = [a for a in alts if a is not None] + [ytm]
        if max(alts) - min(alts) > 0.5:
            rows.append(base | {"ex_date_last": ex["ex_date"],
                                "status": f"yield too sensitive to the exact interest date ({min(alts):.1f}–"
                                          f"{max(alts):.1f}%) — typical near maturity"})
            continue
        dur = modified_duration(flows, settle, ytm)
        rows.append(base | {
            "status": "ok", "ex_date_last": ex["ex_date"], "ex_date_window_days": ex["window_days"],
            "ex_drop": round(ex["drop"], 2), "next_coupon": next_ex,
            "ytm_pct": round(ytm, 2), "tax_equivalent_yield_pct": round(tax_equivalent_yield(ytm, tax_slab_pct), 2),
            "current_yield_pct": round(coupon / 100 * face / price * 100, 2),
            "duration": round(dur, 2), "price_volatility_pct": round(dur * BOND_YIELD_MOVE_PP, 1),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["source"] = "NSE (bhavcopy, DEBT.csv master, live bond quotes)"
    df["fetched_on"] = f"{last_day:%Y-%m-%d}"
    df["nse_live_timestamp"] = live_ts
    df["master_fetched_on"] = nse.debt_master_fetched_on()
    for c in ("ytm_pct", "tax_equivalent_yield_pct"):
        if c not in df:
            df[c] = np.nan
    return df.sort_values(["status", "tax_equivalent_yield_pct"], ascending=[True, False], na_position="last") \
             .reset_index(drop=True)


def load(tax_slab_pct: float = 30.0, today: date | None = None) -> pd.DataFrame:
    """The comparison set: tax-free bonds with a verified yield and recent trading.
    Same columns the analysis modules expect (label, ytm_pct, tax_equivalent_yield_pct, …)."""
    df = load_all(tax_slab_pct, today)
    if df.empty or "ytm_pct" not in df:
        return pd.DataFrame()
    ok = df[(df["status"] == "ok") & (df["days_traded_20"] >= MIN_DAYS_TRADED)].copy()
    if ok.empty:
        return ok
    ok["maturity_date"] = pd.to_datetime(ok["maturity"])
    ok["maturity_year"] = ok["maturity_date"].dt.year
    ok["indicative_ytm_pct"] = ok["ytm_pct"]
    ok["rating"] = ok["rating"].fillna("Not stated by NSE")
    ok["note"] = ""
    # two series of the same issuer/coupon/year would share a label: disambiguate with the NSE symbol
    dup = ok["label"].duplicated(keep=False)
    ok.loc[dup, "label"] = ok.loc[dup, "label"] + " (" + ok.loc[dup, "symbol"] + ")"
    return ok.sort_values("tax_equivalent_yield_pct", ascending=False).reset_index(drop=True)
