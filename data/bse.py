"""BSE (Bombay Stock Exchange) data from BSE's own public files.

BSE's JSON API refuses scripted access, so we use the files BSE publishes for everyone:

* Equity bhavcopy (daily, UDiFF format) -> every BSE-traded equity: scrip code, BSE ticker,
  ISIN, company name, open/high/low/close, previous close, volume. It is the BSE "scrip master"
  of this app, and the ISIN joins a BSE scrip to its NSE symbol for dual-listed companies.
* Corporate-announcements RSS -> the latest filings made to BSE by all listed companies.

Both are cached on disk, so the app keeps working if BSE can't be reached for a while.
"""
from __future__ import annotations

import io
import logging
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

CACHE = Path(__file__).with_name("cache") / "bse"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
           "Referer": "https://www.bseindia.com/"}
BHAV_URL = "https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{d}_F_0000.CSV"
ANN_RSS = "https://www.bseindia.com/data/xml/announcements.xml"


def quote_page(scrip_code: str | int) -> str:
    return f"https://www.bseindia.com/stock-share-price/x/x/{scrip_code}/"


def _get(url: str, timeout: int = 20) -> bytes | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        if r.status_code == 200 and len(r.content) > 500:
            return r.content
    except Exception as exc:
        log.info("BSE fetch failed %s: %s", url, exc)
    return None


def bhavcopy(d: date) -> pd.DataFrame:
    """Equity bhavcopy for one trading day (empty if BSE has none for that date)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"bhav_{d:%Y%m%d}.csv"
    if path.exists():
        raw = path.read_bytes()
    else:
        raw = _get(BHAV_URL.format(d=f"{d:%Y%m%d}"))
        if raw is None:
            return pd.DataFrame()
        path.write_bytes(raw)
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        return pd.DataFrame()
    df.columns = [c.strip() for c in df.columns]
    return df


_LATEST: dict = {}


def latest_bhavcopy(max_back: int = 10) -> tuple[pd.DataFrame, date | None]:
    """Most recent available bhavcopy (walks back over weekends/holidays). Cached 1 hour."""
    hit = _LATEST.get("v")
    if hit and time.time() - hit[0] < 3600:
        return hit[1], hit[2]
    today = datetime.now().date()
    for k in range(max_back):
        d = today - timedelta(days=k)
        if d.weekday() >= 5:
            continue
        df = bhavcopy(d)
        if not df.empty:
            eq = df[df.get("FinInstrmTp", "STK").astype(str).str.upper().isin(["STK"])] if "FinInstrmTp" in df else df
            _LATEST["v"] = (time.time(), eq.reset_index(drop=True), d)
            return _LATEST["v"][1], d
    return pd.DataFrame(), None


def scrip_master() -> pd.DataFrame:
    """bse_code, bse_symbol, isin, name, series, close, prev_close, volume, trade_date."""
    df, d = latest_bhavcopy()
    if df.empty:
        return pd.DataFrame(columns=["bse_code", "bse_symbol", "isin", "name", "series", "close", "prev_close",
                                     "volume", "trade_date"])
    out = pd.DataFrame({
        "bse_code": df["FinInstrmId"].astype(str), "bse_symbol": df["TckrSymb"].astype(str).str.strip(),
        "isin": df["ISIN"].astype(str).str.strip(), "name": df["FinInstrmNm"].astype(str).str.strip(),
        "series": df.get("SctySrs", pd.Series([""] * len(df))).astype(str).str.strip(),
        "open": pd.to_numeric(df.get("OpnPric"), errors="coerce"),
        "high": pd.to_numeric(df.get("HghPric"), errors="coerce"),
        "low": pd.to_numeric(df.get("LwPric"), errors="coerce"),
        "close": pd.to_numeric(df["ClsPric"], errors="coerce"),
        "prev_close": pd.to_numeric(df.get("PrvsClsgPric"), errors="coerce"),
        "volume": pd.to_numeric(df.get("TtlTradgVol"), errors="coerce"),
    })
    out["trade_date"] = d.isoformat() if d else None
    return out.drop_duplicates("bse_code").reset_index(drop=True)


def quote(symbol_or_code: str) -> dict | None:
    """Latest BSE close for a BSE ticker or scrip code (from the official bhavcopy)."""
    m = scrip_master()
    key = str(symbol_or_code).strip().upper()
    hit = m[(m["bse_code"] == key) | (m["bse_symbol"].str.upper() == key)]
    if hit.empty:
        return None
    r = hit.iloc[0]
    chg = (r["close"] / r["prev_close"] - 1) * 100 if r["prev_close"] else None
    return {"exchange": "BSE", "bse_code": r["bse_code"], "bse_symbol": r["bse_symbol"], "name": r["name"],
            "isin": r["isin"], "group": r["series"], "close": r["close"], "prev_close": r["prev_close"],
            "change_pct": None if chg is None else round(chg, 2), "volume": r["volume"],
            "trade_date": r["trade_date"], "source": "BSE equity bhavcopy", "link": quote_page(r["bse_code"])}


# ------------------------------------------------------------------ announcements
def _parse_rss(raw: bytes) -> list[dict]:
    try:
        root = ET.fromstring(raw.decode("utf-8-sig", errors="ignore"))
    except Exception:
        return []
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        when = it.findtext("pubDate") or ""
        try:
            when_iso = datetime.strptime(when.strip(), "%d-%b-%Y %H:%M:%S").isoformat()
        except Exception:
            when_iso = None
        out.append({"company": title.rsplit("(", 1)[0].strip(), "bse_code": (it.findtext("scripcode") or "").strip(),
                    "subject": (it.findtext("description") or "").strip(), "pdf": it.findtext("link"),
                    "published": when_iso, "exchange": "BSE"})
    return out


def announcements_feed() -> list[dict]:
    """Latest BSE corporate announcements (all companies). Every fetch is merged into a rolling
    on-disk archive, so announcements accumulate over time instead of scrolling away."""
    CACHE.mkdir(parents=True, exist_ok=True)
    arch = CACHE / "announcements.jsonl"
    stamp = CACHE / "announcements.fetched"
    rows: dict[str, dict] = {}
    if arch.exists():
        import json
        for line in arch.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                rows[r["pdf"] or r["subject"]] = r
            except Exception:
                pass
    fresh = stamp.exists() and time.time() - stamp.stat().st_mtime < 900
    if not fresh:
        raw = _get(ANN_RSS, timeout=15)
        if raw:
            import json
            for r in _parse_rss(raw):
                rows[r["pdf"] or r["subject"]] = r
            cutoff = (datetime.now() - timedelta(days=120)).isoformat()
            keep = [r for r in rows.values() if (r.get("published") or "9") >= cutoff]
            arch.write_text("\n".join(json.dumps(r) for r in keep), encoding="utf-8")
            stamp.write_text(datetime.now().isoformat())
            rows = {r["pdf"] or r["subject"]: r for r in keep}
    return sorted(rows.values(), key=lambda r: r.get("published") or "", reverse=True)


def announcements(bse_code: str | None, limit: int = 10) -> list[dict]:
    """BSE announcements for one company, newest first, in the shape nse.announcements() uses."""
    if not bse_code:
        return []
    out = []
    for r in announcements_feed():
        if r["bse_code"] == str(bse_code):
            when = r.get("published")
            out.append({"date": datetime.fromisoformat(when).strftime("%d %b %Y") if when else "",
                        "subject": "BSE filing", "detail": r["subject"], "pdf": r["pdf"], "exchange": "BSE"})
    return out[:limit]
