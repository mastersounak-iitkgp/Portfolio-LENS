"""Turn the app's data into retrievable documents.

* ingest_analysis(): everything already gathered for a stock (news, NSE/BSE filings, results,
  price action, analyst views, retail posts — each with its specialist-model sentiment), plus a
  company profile and a fundamentals note.
* ingest_live_news(): live Google News search for any query (a stock not yet indexed, a sector,
  a macro topic), scored by the news FinBERT and stored, so the next question finds it.
* ingest_bse_feed(): the latest BSE corporate announcements for all companies.
* ingest_knowledge(): the curated Indian-market reference notes.
"""
from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import requests

from analysis import sentiment
from data import bse, exchanges

from . import knowledge
from .store import store

log = logging.getLogger(__name__)

TYPE_OF = {"news": "news", "filings": "filing", "financials": "results", "price": "price",
           "analysts": "analyst", "social": "social"}


def _iso(x) -> str | None:
    if x is None:
        return None
    if isinstance(x, datetime):
        return x.astimezone(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds") if x.tzinfo else x.isoformat(timespec="seconds")
    return None


def _date_from_label(label: str | None) -> str | None:
    """'05 Nov' / '05 Nov 2026' -> ISO date (assumes the most recent such date)."""
    if not label:
        return None
    for fmt in ("%d %b %Y", "%d %b"):
        try:
            d = datetime.strptime(label.strip(), fmt)
            if fmt == "%d %b":
                now = datetime.now()
                d = d.replace(year=now.year)
                if d > now + timedelta(days=1):
                    d = d.replace(year=now.year - 1)
            return d.isoformat(timespec="seconds")
        except ValueError:
            continue
    return None


def ingest_analysis(a: dict) -> int:
    """Index one analysed stock (output of server.core.analyze)."""
    sym, info = a["symbol"], a["info"]
    rec = exchanges.listing(sym) or {}
    name = info.get("longName") or rec.get("name") or sym
    docs = []
    for it in a["sentiment"]["items"]:
        dt = TYPE_OF.get(it["source"], it["source"])
        exch = None
        if dt == "filing":
            exch = "BSE" if "bseindia" in (it.get("link") or "") else "NSE"
        docs.append({"text": it["text"], "symbol": sym, "company": name, "doc_type": dt,
                     "source": it.get("outlet") or ("Exchange filing" if dt == "filing" else it["source"]),
                     "exchange": exch, "link": it.get("link"),
                     "date": _date_from_label(it.get("date")) if dt in ("news", "filing", "social") else None,
                     "period": it.get("date") if dt == "results" else None,
                     "sentiment": None if it.get("score") is None else
                     {"label": it["label"], "score": round(it["score"], 3), "model": it.get("model") or "rule"}})
    if info.get("longBusinessSummary"):
        docs.append({"text": info["longBusinessSummary"][:1500], "title": f"{name}: business profile", "symbol": sym,
                     "company": name, "doc_type": "profile", "source": "Company profile (Yahoo Finance)"})
    listing_txt = (f"{name} is listed on {rec.get('exchanges') or 'NSE'}"
                   + (f" (NSE symbol {rec['nse_symbol']}" if rec.get("nse_symbol") else " (")
                   + (f", BSE scrip code {rec['bse_code']}" if rec.get("bse_code") else "") + ")"
                   + (f", ISIN {rec['isin']}" if rec.get("isin") else "") + "."
                   + (f" Sector: {info.get('sector')}; industry: {info.get('industry')}." if info.get("sector") else ""))
    docs.append({"text": listing_txt, "title": f"{name}: listing", "symbol": sym, "company": name,
                 "doc_type": "profile", "source": "NSE/BSE listing files"})
    v = a["verdict"]
    docs.append({"text": f"Dashboard scorecard for {sym}: {v.action} with {v.score}/100. {v.summary} "
                         + " ".join(t for p in v.pillars.values() for _, t in p.reasons),
                 "title": f"{sym}: scorecard", "symbol": sym, "company": name, "doc_type": "fundamentals",
                 "source": "Dashboard scorecard", "date": datetime.now().isoformat(timespec="seconds")})
    return store().upsert(docs)


def _rss(query: str, days: int) -> list[dict]:
    url = f"https://news.google.com/rss/search?q={quote_plus(query + f' when:{days}d')}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        root = ET.fromstring(r.content)
    except Exception as exc:
        log.info("news search failed for %r: %s", query, exc)
        return []
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        src = it.findtext("source") or ""
        if src and title.endswith(f" - {src}"):
            title = title[: -len(src) - 3]
        try:
            pub = parsedate_to_datetime(it.findtext("pubDate"))
        except Exception:
            pub = None
        out.append({"title": title, "source": src, "link": it.findtext("link"), "published": pub})
    out.sort(key=lambda x: x["published"].timestamp() if x["published"] else 0, reverse=True)
    return out


def ingest_live_news(query: str, symbol: str | None = None, days: int = 14, limit: int = 15) -> list[dict]:
    """Search live news, score each headline with the news FinBERT, store, and return the scored items."""
    items = _rss(query, days)[:limit]
    if not items:
        return []
    scores = sentiment.score_texts([i["title"] for i in items], "news")
    docs = []
    for i, s in zip(items, scores):
        docs.append({"text": i["title"], "symbol": symbol, "doc_type": "news" if symbol else "macro",
                     "source": i["source"] or "Google News", "link": i["link"], "date": _iso(i["published"]),
                     "sentiment": {"label": sentiment.label(s["score"]), "score": round(s["score"], 3),
                                   "model": s.get("model")}})
    store().upsert(docs)
    return docs


ROUTINE = ("trading window", "newspaper", "investor meet", "analyst meet", "con. call", "recording", "esop", "esos",
           "certificate", "74(5)", "duplicate share", "record date", "book closure", "transcript", "loss of share")


def ingest_bse_feed() -> int:
    rows = bse.announcements_feed()[:300]
    t = exchanges.table()
    by_code = dict(zip(t["bse_code"].astype(str), t["symbol"]))
    keep = [r for r in rows if r.get("subject") and not any(w in r["subject"].lower() for w in ROUTINE)]
    scores = sentiment.score_texts([r["subject"][:500] for r in keep], "corporate")
    docs = []
    for r, s in zip(keep, scores):
        sym = by_code.get(r["bse_code"])
        docs.append({"text": r["subject"][:800], "title": f"{r['company']} (BSE {r['bse_code']}) filing",
                     "symbol": sym, "company": r["company"], "doc_type": "filing", "exchange": "BSE",
                     "source": "BSE corporate announcement", "link": r.get("pdf"), "date": r.get("published"),
                     "sentiment": {"label": sentiment.label(s["score"]), "score": round(s["score"], 3),
                                   "model": s.get("model")}})
    return store().upsert(docs)


def ingest_knowledge() -> int:
    return store().upsert(knowledge.documents())
