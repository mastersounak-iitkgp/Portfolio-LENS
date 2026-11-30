"""Official NSE company filings (corporate announcements).

NSE's website protects most of its JSON endpoints against automated access.
We make one ordinary request and, if NSE declines, return nothing and let the
UI link the user to the official company page instead. For dependable
programmatic access use a licensed NSE data feed or your broker's API.
"""
from __future__ import annotations

import logging
from datetime import datetime
from urllib.parse import quote

import requests

log = logging.getLogger(__name__)

NSE_BASE = "https://www.nseindia.com"
HEADERS = {"User-Agent": "btp-finance-dashboard/0.1 (personal research tool)", "Accept": "application/json"}


def company_page(symbol: str) -> str:
    return f"{NSE_BASE}/get-quotes/equity?symbol={quote(symbol)}"


def filings_page(symbol: str) -> str:
    return f"{NSE_BASE}/companies-listing/corporate-filings-announcements?symbol={quote(symbol)}"


def screener_page(symbol: str) -> str:
    return f"https://www.screener.in/company/{quote(symbol)}/"


def announcements(symbol: str, limit: int = 10) -> list[dict]:
    """Latest corporate announcements, newest first. Empty list if NSE declines."""
    url = f"{NSE_BASE}/api/corporate-announcements?index=equities&symbol={quote(symbol)}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=8)
        if r.status_code != 200 or not r.headers.get("content-type", "").startswith("application/json"):
            return []
        rows = r.json()
    except Exception as exc:
        log.info("NSE announcements unavailable for %s: %s", symbol, exc)
        return []
    out = []
    for row in rows[:limit]:
        when = row.get("an_dt") or row.get("sort_date")
        try:
            when = datetime.strptime(when, "%d-%b-%Y %H:%M:%S").strftime("%d %b %Y")
        except Exception:
            pass
        out.append({
            "date": when,
            "subject": row.get("desc") or "",
            "detail": (row.get("attchmntText") or "").strip(),
            "pdf": row.get("attchmntFile"),
        })
    return out
