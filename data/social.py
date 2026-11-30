"""Retail-investor posts about an Indian stock from StockTwits' public stream.

StockTwits lists NSE stocks as "<SYMBOL>.NSE" (and some BSE stocks as "<SYMBOL>.BSE").
These short, informal posts are what FinTwitBERT was trained on, so they are scored by that
specialist model rather than by the news model.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone

import requests

log = logging.getLogger(__name__)

URL = "https://api.stocktwits.com/api/2/streams/symbol/{sym}.json"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"}
_URL_RE = re.compile(r"https?://\S+")
_CASHTAG_RE = re.compile(r"\$[A-Z0-9&.\-]+")


def _clean(body: str) -> str:
    text = _URL_RE.sub("", body or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def posts(symbol: str, exchange: str = "NSE", days: int = 45, limit: int = 15) -> list[dict]:
    """Recent posts, newest first: {text, user, published, link, stocktwits_label}. Empty on any failure."""
    sym = f"{symbol}.{exchange}"
    try:
        r = requests.get(URL.format(sym=sym), headers=HEADERS, timeout=10)
        if r.status_code != 200:
            return []
        msgs = r.json().get("messages", [])
    except Exception as exc:
        log.info("StockTwits unavailable for %s: %s", sym, exc)
        return []
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    out = []
    for m in msgs:
        try:
            when = datetime.fromisoformat(m["created_at"].replace("Z", "+00:00"))
        except Exception:
            continue
        if when < cutoff:
            continue
        text = _clean(m.get("body", ""))
        # skip posts that are only a list of tickers or a bare link
        if len(_CASHTAG_RE.sub("", text).strip()) < 25:
            continue
        lab = ((m.get("entities") or {}).get("sentiment") or {}) or {}
        out.append({"text": text[:400], "user": (m.get("user") or {}).get("username", ""), "published": when,
                    "link": f"https://stocktwits.com/{(m.get('user') or {}).get('username', '')}/message/{m.get('id')}",
                    "stocktwits_label": lab.get("basic")})
    return out[:limit]
