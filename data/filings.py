"""Company results as filed with NSE (SEBI 'Integrated Filing — Financials', machine-readable XBRL).

This is the primary source for quarterly and yearly revenue/profit: the numbers are read
straight from the XBRL the company filed, and every figure keeps a link to that filing.

Concepts used (Ind-AS taxonomies published by NSE):
  * Companies & NBFCs  revenue = RevenueFromOperations
  * Banks              revenue = Income  (total income: interest earned + other income)
  * Profit             = profit attributable to owners of the parent when the filing states it
                         (consolidated), else the profit for the period.
Basis: consolidated results when the company files them, else standalone; a series never
mixes the two, so period-to-period comparisons stay like-for-like.
"""
from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from datetime import datetime

import pandas as pd

from . import nse_archive as nse

log = logging.getLogger(__name__)

REVENUE_TAGS = {"company": ["RevenueFromOperations"], "bank": ["Income"]}
REVENUE_LABEL = {"company": "Revenue from operations", "bank": "Total income"}
PROFIT_TAGS = ["ProfitOrLossAttributableToOwnersOfParent",
               "ProfitLossAfterTaxesMinorityInterestAndShareOfProfitLossOfAssociates",
               "ProfitLossForPeriod", "ProfitLossForThePeriod", "ProfitLossFromOrdinaryActivitiesAfterTax"]

EXCEPTIONAL_TAGS = ["ExceptionalItemsBeforeTax", "ExceptionalItems"]
PRE_EXCEPTIONAL_TAGS = ["ProfitBeforeExceptionalItemsAndTax"]


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_xbrl(text: str) -> dict:
    """{'contexts': {id: (start, end, has_dimension)}, 'facts': {(concept, ctx): float}}"""
    root = ET.fromstring(text.encode("utf-8") if isinstance(text, str) else text)
    contexts, facts = {}, {}
    for el in root:
        name = _local(el.tag)
        if name == "context":
            start = end = None
            dim = False
            for sub in el.iter():
                n = _local(sub.tag)
                if n == "startDate":
                    start = sub.text
                elif n in ("endDate", "instant"):
                    end = sub.text
                elif n in ("explicitMember", "typedMember"):
                    dim = True
            contexts[el.get("id")] = (start, end, dim)
        elif el.get("contextRef") and el.text and el.text.strip():
            try:
                facts[(name, el.get("contextRef"))] = float(el.text.strip())
            except ValueError:
                pass
    return {"contexts": contexts, "facts": facts}


def _period_figures(parsed: dict, period_end: str, months: int, kind: str) -> dict | None:
    """Revenue/profit (₹ crore) for the undimensioned context covering `months` up to period_end."""
    lo, hi = (80, 100) if months == 3 else (355, 372)
    ctx = None
    for cid, (start, end, dim) in parsed["contexts"].items():
        if dim or not start or not end or end != period_end:
            continue
        days = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).days
        if lo <= days <= hi:
            ctx = cid
            break
    if ctx is None:
        return None
    f = parsed["facts"]
    rev_tag = next((t for t in REVENUE_TAGS[kind] if (t, ctx) in f), None)
    # Some filers leave "attributable to owners" at 0 while reporting the period's profit; a zero
    # there with a non-zero period profit means the field wasn't filled, so skip it.
    present = [t for t in PROFIT_TAGS if (t, ctx) in f]
    nonzero = [t for t in present if f[(t, ctx)] != 0]
    prof_tag = (nonzero or present or [None])[0]
    if not rev_tag and not prof_tag:
        return None
    exc_tag = next((t for t in EXCEPTIONAL_TAGS if (t, ctx) in f), None)
    pre_tag = next((t for t in PRE_EXCEPTIONAL_TAGS if (t, ctx) in f), None)
    return {"revenue": f[(rev_tag, ctx)] / 1e7 if rev_tag else None,
            "profit": f[(prof_tag, ctx)] / 1e7 if prof_tag else None,
            "exceptional": f[(exc_tag, ctx)] / 1e7 if exc_tag else None,
            "pre_exceptional_pbt": f[(pre_tag, ctx)] / 1e7 if pre_tag else None,
            "revenue_concept": rev_tag, "profit_concept": prof_tag}


def results(symbol: str, max_filings: int = 10) -> dict:
    """Official results for one company.

    Returns {basis, kind, revenue_label, quarterly: [...], yearly: [...], source} where each row is
    {period_end, label, revenue, profit, audited, filed, xbrl, ixbrl, revenue_concept, profit_concept}.
    Empty lists if NSE has no integrated filings for the company (or is unreachable).
    """
    idx = [r for r in nse.filings_index(symbol) if "Financials" in (r.get("type") or "") and r.get("xbrl")]
    out = {"symbol": symbol, "basis": None, "kind": None, "revenue_label": None, "quarterly": [], "yearly": [],
           "source": nse.FILINGS_URL.format(s=symbol)}
    if not idx:
        return out
    latest_q = max(datetime.strptime(r["qe_Date"], "%d-%b-%Y") for r in idx)
    has_cons = any(r.get("consolidated") == "Consolidated" and datetime.strptime(r["qe_Date"], "%d-%b-%Y") == latest_q
                   for r in idx)
    basis = "Consolidated" if has_cons else "Standalone"
    # one filing per period: the latest revision
    chosen: dict[str, dict] = {}
    for r in idx:
        if r.get("consolidated") != basis:
            continue
        key = r["qe_Date"]
        stamp = r.get("broadcast_Date") or r.get("creation_Date")
        try:
            when = datetime.strptime(stamp, "%d-%b-%Y %H:%M:%S")
        except (TypeError, ValueError):
            when = datetime.strptime(key, "%d-%b-%Y")
        if key not in chosen or when > chosen[key]["_when"]:
            chosen[key] = r | {"_when": when}
    periods = sorted(chosen.values(), key=lambda r: r["_when"], reverse=True)[:max_filings]
    kind = "bank" if any("BANKING" in r["xbrl"].upper() for r in periods) else "company"
    out |= {"basis": basis, "kind": kind, "revenue_label": REVENUE_LABEL[kind]}
    for r in periods:
        text = nse.fetch_text(r["xbrl"], r["xbrl"].rsplit("/", 1)[-1])
        if not text:
            continue
        try:
            parsed = parse_xbrl(text)
        except ET.ParseError as exc:
            log.warning("bad XBRL %s: %s", r["xbrl"], exc)
            continue
        end = datetime.strptime(r["qe_Date"], "%d-%b-%Y").date().isoformat()
        meta = {"period_end": end, "audited": r.get("audited"), "filed": r.get("broadcast_Date") or r.get("creation_Date"),
                "xbrl": r["xbrl"], "ixbrl": r.get("ixbrl"), "revision": r.get("type_Sub")}
        q = _period_figures(parsed, end, 3, kind)
        if q:
            out["quarterly"].append(meta | q | {"label": datetime.fromisoformat(end).strftime("%b %Y")})
        y = _period_figures(parsed, end, 12, kind)
        if y:
            out["yearly"].append(meta | y | {"label": f"FY{datetime.fromisoformat(end).year}"})
    out["quarterly"].sort(key=lambda x: x["period_end"])
    out["yearly"].sort(key=lambda x: x["period_end"])
    return out


def quarterly_frame(res: dict) -> pd.DataFrame:
    """Quarterly results in the shape the evidence module expects: index 'Sep 2026', columns
    Revenue / Net Profit (₹ crore), oldest first. Filing links ride along in .attrs."""
    rows = res.get("quarterly") or []
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame({"Revenue": [r["revenue"] for r in rows], "Net Profit": [r["profit"] for r in rows],
                       "Exceptional": [r.get("exceptional") for r in rows],
                       "Pre-exceptional PBT": [r.get("pre_exceptional_pbt") for r in rows]},
                      index=[r["label"] for r in rows])
    df.attrs = {"source": "NSE integrated filing (XBRL)", "basis": res.get("basis"),
                "revenue_label": res.get("revenue_label"),
                "links": {r["label"]: r.get("ixbrl") or r["xbrl"] for r in rows}}
    return df


def yearly_frame(res: dict) -> pd.DataFrame:
    rows = res.get("yearly") or []
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame({"Revenue": [r["revenue"] for r in rows], "Net Profit": [r["profit"] for r in rows],
                       "Exceptional": [r.get("exceptional") for r in rows],
                       "Pre-exceptional PBT": [r.get("pre_exceptional_pbt") for r in rows]},
                      index=[int(r["label"][2:]) for r in rows])
    df.attrs = {"source": "NSE integrated filing (XBRL)", "basis": res.get("basis"),
                "links": {int(r["label"][2:]): r.get("ixbrl") or r["xbrl"] for r in rows}}
    return df
