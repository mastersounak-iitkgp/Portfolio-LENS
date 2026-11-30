"""Collect evidence about a stock from EVERY data source, as short statements.

Sources
  news        Google News headlines (last 30 days)
  filings     Official NSE corporate announcements
  financials  Quarterly / yearly results (revenue, profit, margins)
  price       Price action vs the market (NIFTY 50), trend, 52-week range
  analysts    Brokerage price targets and consensus rating

Numbers are turned into plain factual sentences ("Quarterly net profit fell 45%
year-on-year") so that ONE finance language model (FinBERT) can read every
source the same way it reads news.

Only "direction of change" statements are verbalised — rose/fell, gained/lost,
above/below trend, upside/downside, profit/loss. We tested FinBERT on level
comparisons ("P/E 11.7 vs peer median 15", "debt 2.5x equity") and it gets
those wrong, so valuation, debt and volatility LEVELS are handled by the
rule-based scorecard pillars instead (see recommendation.py).

Each item:
  {source, text, date, link, method}
  method = "finbert"  -> scored by the finance model
           "rule"     -> fixed score in `rule_score` (analyst consensus rating)
           "routine"  -> shown but not scored (procedural filings)
"""
from __future__ import annotations

import math

import pandas as pd

SOURCES = {
    "news": "News headlines",
    "financials": "Financial results",
    "price": "Price action",
    "analysts": "Analyst views",
    "filings": "Official NSE/BSE filings",
    "social": "Retail investor posts",
}

# Procedural filings carry no information about the business.
ROUTINE_FILING_WORDS = (
    "trading window", "newspaper", "analysts/institutional investor meet", "schedule of analyst",
    "con. call", "link of recording", "esop", "esos", "esps", "certificate under", "74(5)",
    "loss of share", "duplicate share", "shareholders meeting", "record date", "book closure",
    "investor presentation", "transcript", "change in rta", "registrar",
)

ANALYST_RATING_SCORE = {  # Yahoo consensus key -> sentiment
    "strong_buy": 0.8, "buy": 0.5, "outperform": 0.4, "hold": 0.0,
    "underperform": -0.5, "sell": -0.6, "strong_sell": -0.8,
}


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def _cr(x: float) -> str:
    return f"Rs {abs(x):,.0f} crore"


def _change(cur: float, prev: float) -> float | None:
    if not (_ok(cur) and _ok(prev)) or prev <= 0 or cur <= 0:
        return None
    return (cur / prev - 1) * 100


def _profit_sentence(label: str, cur: float, prev: float, period: str) -> str | None:
    """Handles losses properly — % change from a negative base is meaningless."""
    if not (_ok(cur) and _ok(prev)):
        return None
    if cur >= 0 and prev >= 0:
        ch = _change(cur, prev)
        if ch is None or abs(ch) < 2:
            return f"{label} was flat {period} at {_cr(cur)}."
        return f"{label} {'rose' if ch > 0 else 'fell'} {abs(ch):.0f}% {period} to {_cr(cur)}."
    if cur < 0 <= prev:
        return f"The company swung to a net loss of {_cr(cur)} from a profit of {_cr(prev)} {period}."
    if cur >= 0 > prev:
        return f"The company swung to a net profit of {_cr(cur)} from a loss of {_cr(prev)} {period}."
    # both losses
    verb = "narrowed" if abs(cur) < abs(prev) else "widened"
    return f"Net loss {verb} to {_cr(cur)} from {_cr(prev)} {period}."


def _material_exceptional(df: pd.DataFrame, d) -> bool:
    """True when a period's net result is materially driven by exceptional (one-time) items."""
    if "Exceptional" not in df or "Net Profit" not in df:
        return False
    exc, prof = df.loc[d, "Exceptional"], df.loc[d, "Net Profit"]
    return _ok(exc) and exc != 0 and _ok(prof) and abs(exc) >= 0.25 * max(abs(prof), 1)


def _compare_profit(df: pd.DataFrame, label: str, cur, base, period: str) -> str | None:
    """Net profit comparison — or, if either period has a material one-off item, the comparison of
    profit before exceptional items and tax (labelled as such), so a one-time gain or charge
    is never read as a change in the business."""
    if _material_exceptional(df, cur) or _material_exceptional(df, base):
        pre = df["Pre-exceptional PBT"] if "Pre-exceptional PBT" in df else None
        if pre is not None and _ok(pre[cur]) and _ok(pre[base]):
            text = _profit_sentence(label.replace("net profit", "profit before exceptional items and tax"),
                                    pre[cur], pre[base], period)
            if text:
                for a, b in (("Net loss", "Loss before exceptional items and tax"),
                             ("net loss", "loss before exceptional items and tax"),
                             ("net profit", "profit before exceptional items and tax")):
                    text = text.replace(a, b)
            return text
        return None  # can't compare like with like -> say nothing
    return _profit_sentence(label, df.loc[cur, "Net Profit"], df.loc[base, "Net Profit"], period)


def _exceptional_sentence(df: pd.DataFrame, d, name: str) -> str | None:
    if not _material_exceptional(df, d):
        return None
    exc = df.loc[d, "Exceptional"]
    pre = df.loc[d, "Pre-exceptional PBT"] if "Pre-exceptional PBT" in df else None
    tail = (f"; before exceptional items and tax the result was {'a loss of ' if pre < 0 else ''}{_cr(pre)}"
            if _ok(pre) else "")
    return (f"The {name} net result includes a one-time exceptional {'gain' if exc > 0 else 'charge'} "
            f"of {_cr(exc)}{tail}.")


def _quarter_items(q: pd.DataFrame) -> list[dict]:
    if q is None or q.empty:
        return []
    links, outlet = q.attrs.get("links", {}), q.attrs.get("source") or "Yahoo Finance"
    q = q.copy()
    q.index = pd.to_datetime(q.index, format="%b %Y", errors="coerce")
    q = q[~q.index.isna()].sort_index()
    if q.empty:
        return []
    items = []
    latest = q.index[-1]
    qname = latest.strftime("%b %Y")
    prev_q = q.index[-2] if len(q) > 1 else None
    year_ago = [d for d in q.index if d.month == latest.month and d.year == latest.year - 1]
    year_ago = year_ago[0] if year_ago else None

    def add(text):
        if text:
            items.append({"source": "financials", "text": text, "date": qname, "link": links.get(qname),
                          "outlet": outlet, "method": "finbert"})

    if "Revenue" in q:
        r = q["Revenue"]
        if year_ago is not None:
            ch = _change(r[latest], r[year_ago])
            if ch is not None:
                add(f"Quarterly revenue {'rose' if ch > 0 else 'fell'} {abs(ch):.0f}% year-on-year to "
                    f"{_cr(r[latest])} in the {qname} quarter.")
        if prev_q is not None:
            ch = _change(r[latest], r[prev_q])
            if ch is not None and abs(ch) >= 2:
                add(f"Quarterly revenue {'rose' if ch > 0 else 'fell'} {abs(ch):.0f}% from the previous quarter.")
    if "Net Profit" in q:
        p = q["Net Profit"]
        if year_ago is not None:
            add(_compare_profit(q, "Quarterly net profit", latest, year_ago, "year-on-year"))
        if prev_q is not None:
            add(_compare_profit(q, "Quarterly net profit", latest, prev_q, "from the previous quarter"))
        if _ok(p[latest]) and p[latest] < 0 and year_ago is None:
            add(f"The company reported a net loss of {_cr(p[latest])} in the {qname} quarter.")
    # One-off (exceptional) items can flip a loss into a profit; say so, so neither FinBERT nor the
    # AI analyst reads a one-time gain as a business improvement.
    for d in [x for x in dict.fromkeys((latest, prev_q, year_ago)) if x is not None]:
        text = _exceptional_sentence(q, d, f"{d.strftime('%b %Y')} quarter's")
        if text:
            items.append({"source": "financials", "date": d.strftime("%b %Y"), "link": links.get(d.strftime("%b %Y")),
                          "outlet": outlet, "method": "finbert", "text": text})
    return items


def _annual_items(y: pd.DataFrame) -> list[dict]:
    if y is None or y.empty or len(y) < 2:
        return []
    items = []
    cur, prev = y.index[-1], y.index[-2]
    period = f"in FY{cur} compared with FY{prev}"
    links, outlet = y.attrs.get("links", {}), y.attrs.get("source") or "Yahoo Finance"

    def add(text):
        if text:
            items.append({"source": "financials", "text": text, "date": f"FY{cur}", "link": links.get(cur),
                          "outlet": outlet, "method": "finbert"})

    if "Revenue" in y:
        ch = _change(y.loc[cur, "Revenue"], y.loc[prev, "Revenue"])
        if ch is not None:
            add(f"Annual revenue {'grew' if ch > 0 else 'declined'} {abs(ch):.0f}% {period}.")
    if "Net Profit" in y:
        add(_compare_profit(y, "Annual net profit", cur, prev, period))
        for d in (cur, prev):
            add(_exceptional_sentence(y, d, f"FY{d}"))
        if "Revenue" in y and not (_material_exceptional(y, cur) or _material_exceptional(y, prev)):
            m_cur = y.loc[cur, "Net Profit"] / y.loc[cur, "Revenue"] * 100 if y.loc[cur, "Revenue"] else None
            m_prev = y.loc[prev, "Net Profit"] / y.loc[prev, "Revenue"] * 100 if y.loc[prev, "Revenue"] else None
            if _ok(m_cur) and _ok(m_prev) and abs(m_cur - m_prev) >= 1 and m_cur > 0 and m_prev > 0:
                add(f"Net profit margin {'improved' if m_cur > m_prev else 'declined'} to {m_cur:.1f}% "
                    f"from {m_prev:.1f}% a year earlier.")
    return items


def _price_items(rr: dict, bench_1y: float | None, info: dict) -> list[dict]:
    items = []

    def add(text):
        items.append({"source": "price", "text": text, "date": "today", "link": None,
                      "outlet": "Computed from NSE prices (via Yahoo Finance)", "method": "finbert"})

    r1y, r1m = rr.get("return_1y_pct"), rr.get("return_1m_pct")
    if _ok(r1y):
        move = "gained" if r1y >= 0 else "fallen"
        if _ok(bench_1y):
            diff = r1y - bench_1y
            rel = "outperforming" if diff >= 0 else "underperforming"
            add(f"The stock has {move} {abs(r1y):.0f}% over the past year, {rel} the NIFTY 50 by "
                f"{abs(diff):.0f} percentage points.")
        else:
            add(f"The stock has {move} {abs(r1y):.0f}% over the past year.")
    if _ok(r1m) and abs(r1m) >= 3:
        add(f"The stock has {'risen' if r1m > 0 else 'fallen'} {abs(r1m):.0f}% over the past month.")
    last, d200 = rr.get("last"), rr.get("dma200")
    if _ok(last) and _ok(d200):
        add(f"The share price is trading {'above' if last > d200 else 'below'} its 200-day moving average.")
    lo, hi = info.get("fiftyTwoWeekLow"), info.get("fiftyTwoWeekHigh")
    if _ok(last) and _ok(lo) and last <= lo * 1.10:
        add("The stock is trading near its 52-week low.")
    elif _ok(last) and _ok(hi) and last >= hi * 0.90:
        add("The stock is trading near its 52-week high.")
    return items


def _analyst_items(info: dict, last: float | None) -> list[dict]:
    items = []
    n = info.get("numberOfAnalystOpinions")
    tgt = info.get("targetMeanPrice")
    if _ok(tgt) and _ok(last) and last > 0 and n:
        up = (tgt / last - 1) * 100
        items.append({"source": "analysts", "date": "consensus", "link": None, "method": "finbert",
                      "outlet": "Yahoo Finance analyst consensus",
                      "text": f"Analysts' average price target of Rs {tgt:.2f} implies {abs(up):.0f}% "
                              f"{'upside' if up >= 0 else 'downside'} from the current price ({n} analysts)."})
    key = (info.get("recommendationKey") or "").lower()
    if key in ANALYST_RATING_SCORE and n:
        items.append({"source": "analysts", "date": "consensus", "link": None, "method": "rule",
                      "outlet": "Yahoo Finance analyst consensus",
                      "rule_score": ANALYST_RATING_SCORE[key],
                      "text": f"Consensus analyst rating: {key.replace('_', ' ').title()} ({n} analysts)."})
    return items


def _filing_items(filings: list[dict]) -> list[dict]:
    items = []
    for f in filings or []:
        text = f"{f['subject']}: {f['detail']}".strip(": ")[:400]
        routine = any(w in text.lower() for w in ROUTINE_FILING_WORDS)
        items.append({"source": "filings", "text": text, "date": f.get("date"), "link": f.get("pdf"),
                      "method": "routine" if routine else "finbert"})
    return items


def _news_items(headlines: list[dict]) -> list[dict]:
    return [{"source": "news", "text": h["title"], "link": h.get("link"), "method": "finbert",
             "date": h["published"].strftime("%d %b") if h.get("published") else "",
             "outlet": h.get("source", "")}
            for h in headlines or []]


def _social_items(posts: list[dict]) -> list[dict]:
    return [{"source": "social", "text": p["text"], "link": p.get("link"), "method": "finbert",
             "date": p["published"].strftime("%d %b") if p.get("published") else "",
             "outlet": f"StockTwits @{p.get('user', '')}"}
            for p in posts or []]


def collect(info: dict, rr: dict, bench_1y: float | None, quarterly: pd.DataFrame,
            yearly: pd.DataFrame, headlines: list[dict], filings: list[dict],
            social_posts: list[dict] | None = None) -> list[dict]:
    return (_news_items(headlines) + _quarter_items(quarterly) + _annual_items(yearly)
            + _price_items(rr, bench_1y, info) + _analyst_items(info, rr.get("last"))
            + _filing_items(filings) + _social_items(social_posts or []))
