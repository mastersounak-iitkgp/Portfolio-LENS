"""Recent news headlines from the public Google News RSS feed."""
from __future__ import annotations

import logging
import random
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import requests

log = logging.getLogger(__name__)

# The default python-requests UA gets throttled (503) much sooner than a browser's.
_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
            "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.8"}

# Company names read better in a news search than ticker symbols.
SEARCH_NAMES = {
    "IDEA": "Vodafone Idea",
    "YESBANK": "Yes Bank",
    "SUZLON": "Suzlon Energy",
    "JPPOWER": "Jaiprakash Power Ventures",
    "RPOWER": "Reliance Power",
    "SOUTHBANK": "South Indian Bank",
    "TRIDENT": "Trident Ltd",
    "HCC": "Hindustan Construction Company",
}


def search_name(symbol: str, long_name: str | None = None) -> str:
    if symbol in SEARCH_NAMES:
        return SEARCH_NAMES[symbol]
    if long_name:
        return long_name.replace(" Limited", "").replace(" Ltd.", "").replace(" Ltd", "")
    return symbol


_GOOGLE_BLOCKED_UNTIL = 0.0  # Google answers a "Sorry..." 503 page once it flags the IP


def _fetch_xml(url: str) -> ET.Element | None:
    """GET an RSS feed with two retries on transient 429/5xx. Raises on the final failure."""
    for attempt in range(3):
        r = requests.get(url, timeout=10, headers=_HEADERS)
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            time.sleep(1.0 * (attempt + 1) + random.random())
            continue
        r.raise_for_status()
        return ET.fromstring(r.content)
    return None


def _parse(root: ET.Element, source_tag: str) -> list[dict]:
    items = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        source = (it.findtext(source_tag) or "").strip()
        # Google appends " - Source" to titles; strip it for cleaner sentiment.
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        try:
            published = parsedate_to_datetime(it.findtext("pubDate"))
        except Exception:
            published = None
        if title:
            items.append({"title": title, "source": source, "link": it.findtext("link"), "published": published})
    return items


def _google(name: str, days: int) -> list[dict] | None:
    global _GOOGLE_BLOCKED_UNTIL
    if time.time() < _GOOGLE_BLOCKED_UNTIL:
        return None
    q = f'"{name}" share OR stock when:{days}d'
    try:
        root = _fetch_xml(f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en")
    except Exception as exc:
        if "503" in str(exc) or "429" in str(exc):
            _GOOGLE_BLOCKED_UNTIL = time.time() + 600  # skip Google for 10 min, use the fallback
        log.warning("Google News failed for %s: %s", name, exc)
        return None
    return _parse(root, "source") if root is not None else None


def _bing(name: str, days: int) -> list[dict] | None:
    # Bing's RSS returns nothing for an OR query, so ask twice and merge.
    roots = []
    for q in (f'"{name}" share', f'"{name}" stock'):
        try:
            r = _fetch_xml(f"https://www.bing.com/news/search?q={quote_plus(q)}&format=rss&mkt=en-IN")
            if r is not None:
                roots.append(r)
        except Exception as exc:
            log.warning("Bing News failed for %s: %s", name, exc)
    if not roots:
        return None
    root = ET.Element("rss")
    for r in roots:
        root.extend(r.iter("item"))
    items = _parse(root, "{https://www.bing.com/news/search?q=%s&format=rss&mkt=en-IN}Source")
    if not any(i["source"] for i in items):  # namespace URI varies with the query; match any *Source tag
        items = []
        for it in root.iter("item"):
            src = next((c.text for c in it if c.tag.endswith("}Source")), "") or ""
            try:
                published = parsedate_to_datetime(it.findtext("pubDate"))
            except Exception:
                published = None
            title = (it.findtext("title") or "").strip()
            if title:
                items.append({"title": title, "source": src.strip(), "link": it.findtext("link"),
                              "published": published})
    import datetime as dt
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
    seen, out = set(), []
    for i in items:
        if i["title"] in seen or (i["published"] and i["published"] < cutoff):
            continue
        seen.add(i["title"])
        out.append(i)
    return out


def headlines(symbol: str, long_name: str | None = None, days: int = 30, limit: int = 25) -> list[dict]:
    """Google News first; Bing News when Google errors or blocks (it 503s bursts of requests)."""
    name = search_name(symbol, long_name)
    items = _google(name, days)
    if not items:
        items = _bing(name, days) or []
    if not items:
        log.warning("news fetch failed for %s (Google and Bing)", symbol)
    items.sort(key=lambda x: x["published"].timestamp() if x["published"] else 0, reverse=True)
    return items[:limit]
