"""Overall Buy / Hold / Sell signal.

A transparent scorecard, not a black box: five pillars, each scored 0-100 with
plain-English reasons, combined with fixed weights. This is an educational
signal, not investment advice.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import metrics

# Sentiment = FinBERT reading of ALL evidence (news, filings, results, price
# action, analysts) and carries the most weight. The other pillars cover what
# FinBERT can't judge reliably: valuation, debt and volatility LEVELS.
WEIGHTS = {"valuation": 0.15, "health": 0.20, "trend": 0.10, "risk": 0.15, "sentiment": 0.40}
PILLAR_NAMES = {
    "valuation": "Price vs value",
    "health": "Business health",
    "trend": "Price trend",
    "risk": "Risk / stability",
    "sentiment": "AI sentiment (all data)",
}
SOURCE_NAMES = {"news": "news", "financials": "financial results", "price": "price action",
                "analysts": "analyst views", "filings": "NSE/BSE filings",
                "social": "retail investor posts"}
BUY_AT, SELL_BELOW = 62, 45


@dataclass
class Pillar:
    score: float | None
    reasons: list[tuple[str, str]] = field(default_factory=list)  # (tone, text) tone in good/bad/neutral


@dataclass
class Verdict:
    action: str          # BUY / HOLD / SELL
    score: float         # 0-100
    confidence: str      # High / Medium / Low
    pillars: dict[str, Pillar]
    summary: str


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _valuation(info, med) -> Pillar:
    p = Pillar(None)
    pe, mpe = info.get("trailingPE"), med.get("pe")
    pb, mpb = info.get("priceToBook"), med.get("pb")
    scores = []
    eps = info.get("trailingEps")
    if pe is None and eps is not None and eps < 0:
        scores.append(25)
        p.reasons.append(("bad", "The company made a loss last year, so there are no profits backing the share price."))
    elif pe is not None and pe > 0:
        if mpe and mpe > 0:
            ratio = pe / mpe
            if ratio < 0.8:
                scores.append(75); p.reasons.append(("good", f"Cheaper than peers: you pay ₹{pe:.0f} per ₹1 of yearly profit vs ₹{mpe:.0f} for similar companies."))
            elif ratio <= 1.2:
                scores.append(55); p.reasons.append(("neutral", f"Priced in line with peers (P/E {pe:.0f} vs peer median {mpe:.0f})."))
            else:
                scores.append(35); p.reasons.append(("bad", f"Expensive vs peers: P/E {pe:.0f} vs peer median {mpe:.0f}."))
        else:
            scores.append(50)
    if pb is not None and pb > 0:
        if mpb and mpb > 0:
            if pb < 0.8 * mpb:
                scores.append(70); p.reasons.append(("good", f"Trades at {pb:.1f}× its book value — below peers ({mpb:.1f}×)."))
            elif pb > 1.3 * mpb:
                scores.append(35); p.reasons.append(("bad", f"Trades at {pb:.1f}× book value — well above peers ({mpb:.1f}×)."))
            else:
                scores.append(55)
    elif pb is not None and pb <= 0:
        scores.append(15); p.reasons.append(("bad", "Book value is negative — past losses have wiped out shareholder equity."))
    p.score = _avg(scores)
    return p


def _health(info, is_bank: bool) -> Pillar:
    p = Pillar(None)
    s = []
    roe = info.get("returnOnEquity")
    if roe is not None:
        if roe >= 15: s.append(85); p.reasons.append(("good", f"Strong return on equity of {roe:.0f}% — the business earns well on shareholders' money."))
        elif roe >= 8: s.append(60); p.reasons.append(("neutral", f"Return on equity of {roe:.0f}% is average."))
        elif roe >= 0: s.append(35); p.reasons.append(("bad", f"Return on equity of {roe:.0f}% is weak."))
        else: s.append(10); p.reasons.append(("bad", f"Return on equity is negative ({roe:.0f}%) — it is losing shareholders' money."))
    de = info.get("debtToEquity")
    if de is not None and not is_bank:
        if de < 0.5: s.append(85); p.reasons.append(("good", f"Low debt (debt is {de:.1f}× equity)."))
        elif de < 1.5: s.append(55); p.reasons.append(("neutral", f"Moderate debt ({de:.1f}× equity)."))
        else: s.append(20); p.reasons.append(("bad", f"Heavy debt ({de:.1f}× equity) — interest costs eat into profit."))
    pm = info.get("profitMargins")
    if pm is not None:
        if pm >= 10: s.append(80); p.reasons.append(("good", f"Keeps ₹{pm:.0f} as profit from every ₹100 of sales."))
        elif pm >= 0: s.append(55)
        else: s.append(15); p.reasons.append(("bad", f"Loses ₹{abs(pm):.0f} on every ₹100 of sales."))
    rg = info.get("revenueGrowth")
    if rg is not None:
        if rg >= 10: s.append(80); p.reasons.append(("good", f"Sales growing fast ({rg:.0f}% vs last year)."))
        elif rg >= 0: s.append(55)
        else: s.append(25); p.reasons.append(("bad", f"Sales shrinking ({rg:.0f}% vs last year)."))
    p.score = _avg(s)
    return p


def _trend(rr, bench_ret_6m) -> Pillar:
    p = Pillar(None)
    s = []
    last, d50, d200 = rr.get("last"), rr.get("dma50"), rr.get("dma200")
    if last and d200:
        if last > d200: s.append(70); p.reasons.append(("good", "Price is above its 200-day average — the long-term trend is up."))
        else: s.append(30); p.reasons.append(("bad", "Price is below its 200-day average — the long-term trend is down."))
    if last and d50:
        s.append(65 if last > d50 else 35)
    r6 = rr.get("return_6m_pct")
    if r6 is not None and bench_ret_6m is not None:
        diff = r6 - bench_ret_6m
        if diff > 5: s.append(75); p.reasons.append(("good", f"Beat the NIFTY 50 by {diff:.0f} points over 6 months."))
        elif diff < -5: s.append(30); p.reasons.append(("bad", f"Lagged the NIFTY 50 by {abs(diff):.0f} points over 6 months."))
        else: s.append(50)
    r = rr.get("rsi")
    if r is not None:
        if r > 70: s.append(35); p.reasons.append(("neutral", f"RSI {r:.0f}: rose very fast recently and may cool off."))
        elif r < 30: s.append(55); p.reasons.append(("neutral", f"RSI {r:.0f}: heavily sold recently; may bounce, but falling stocks can keep falling."))
    p.score = _avg(s)
    return p


def _risk(rr) -> Pillar:
    p = Pillar(None)
    v, dd = rr.get("volatility_pct"), rr.get("max_drawdown_pct")
    s = []
    if v is not None:
        lbl = metrics.risk_label(v)
        s.append({"Low": 85, "Moderate": 60, "High": 40, "Very high": 20}[lbl])
        p.reasons.append(("good" if lbl in ("Low", "Moderate") else "bad",
                          f"{lbl} risk: the price typically swings about ±{v:.0f}% in a year."))
    if dd is not None:
        s.append(max(0, 100 + dd * 1.5))
        if dd < -40:
            p.reasons.append(("bad", f"At its worst in the last year it was {abs(dd):.0f}% below its peak."))
    p.score = _avg(s)
    return p


def _tone(score: float) -> str:
    return "good" if score >= 0.15 else "bad" if score <= -0.15 else "neutral"


def _sentiment(sent) -> Pillar:
    if not sent or not sent.get("items"):
        return Pillar(None, [("neutral", "Not enough news or data to judge the sentiment.")])
    sc = sent["score"]
    reasons = []
    if "sources" in sent:  # all-data sentiment
        reasons.append((_tone(sc), f"Finance AI (FinBERT) reads the overall picture as {sent['label'].lower()} "
                                   f"({sc:+.2f} on a −1…+1 scale, {sent['coverage']})."))
        for src, s in sent["sources"].items():
            if s["score"] is not None:
                reasons.append((_tone(s["score"]), f"{SOURCE_NAMES.get(src, src).capitalize()}: "
                                                   f"{s['label'].lower()} ({s['score']:+.2f}, {s['n_scored']} items)."))
    else:  # news-only (legacy)
        c = sent["counts"]
        reasons.append((_tone(sc), f"News mood is {sent['label'].lower()}: {c.get('Positive', 0)} positive, "
                                   f"{c.get('Neutral', 0)} neutral, {c.get('Negative', 0)} negative headlines."))
    return Pillar(max(0, min(100, 50 + sc * 60)), reasons)


def evaluate(info: dict, rr: dict, peer_med: dict, sentiment: dict | None,
             bench_ret_6m: float | None, is_bank: bool = False) -> Verdict:
    pillars = {
        "valuation": _valuation(info, peer_med),
        "health": _health(info, is_bank),
        "trend": _trend(rr, bench_ret_6m),
        "risk": _risk(rr),
        "sentiment": _sentiment(sentiment),
    }
    have = {k: p for k, p in pillars.items() if p.score is not None}
    wsum = sum(WEIGHTS[k] for k in have) or 1
    score = sum(WEIGHTS[k] * p.score for k, p in have.items()) / wsum if have else 50
    # Decide on the score as displayed (1 dp), so "62.0/100" can never show as HOLD.
    score = round(score, 1)
    action = "BUY" if score >= BUY_AT else "SELL" if score < SELL_BELOW else "HOLD"
    confidence = "High" if len(have) == 5 else "Medium" if len(have) >= 3 else "Low"

    best = max(have.items(), key=lambda kv: kv[1].score, default=None)
    worst = min(have.items(), key=lambda kv: kv[1].score, default=None)
    summary = {
        "BUY": "Looks healthier than most similar stocks right now.",
        "HOLD": "Mixed picture — no strong reason to add more or to exit.",
        "SELL": "Several warning signs — consider reducing or switching to a stronger alternative.",
    }[action]
    if best and worst and best[0] != worst[0]:
        summary += f" Strongest: {PILLAR_NAMES[best[0]].lower()}. Weakest: {PILLAR_NAMES[worst[0]].lower()}."
    return Verdict(action, score, confidence, pillars, summary)
