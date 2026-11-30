"""Official NSE data, fetched directly from NSE and cached on disk.

Sources (all published by NSE itself):
  * Daily CM bhavcopy (official end-of-day prices for every security, incl. bonds)
      https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_<YYYYMMDD>_F_0000.csv.zip
  * Debt security master (issuer, coupon, face value, redemption date)
      https://nsearchives.nseindia.com/content/equities/DEBT.csv
  * Live bond quotes, capital-market segment
      https://www.nseindia.com/api/liveBonds-traded-on-cm?type=bonds
  * Integrated filings (company results filed with the exchange, with XBRL)
      https://www.nseindia.com/api/integrated-filing-results?index=equities&symbol=<SYM>

Every function returns empty data on failure (never raises) and records when/where
the data came from so the UI can cite it.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

CACHE = Path(__file__).with_name("cache") / "nse"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/124.0 Safari/537.36",
           "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/"}
ARCHIVE = "https://nsearchives.nseindia.com"
API = "https://www.nseindia.com/api"

BHAV_URL = ARCHIVE + "/content/cm/BhavCopy_NSE_CM_0_0_0_{d}_F_0000.csv.zip"
DEBT_MASTER_URL = ARCHIVE + "/content/equities/DEBT.csv"
LIVE_BONDS_URL = API + "/liveBonds-traded-on-cm?type=bonds"
FILINGS_URL = API + "/integrated-filing-results?index=equities&symbol={s}"
BHAV_KEEP = ["TradDt", "ISIN", "TckrSymb", "SctySrs", "FinInstrmNm", "OpnPric", "HghPric", "LwPric",
             "ClsPric", "LastPric", "PrvsClsgPric", "TtlTradgVol", "TtlTrfVal", "TtlNbOfTxsExctd"]


def _get(url: str, timeout: int = 20) -> requests.Response | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        return r if r.status_code == 200 else None
    except Exception as exc:
        log.info("NSE fetch failed %s: %s", url, exc)
        return None


def _fresh(path: Path, max_age_s: float) -> bool:
    return path.exists() and time.time() - path.stat().st_mtime < max_age_s


# ------------------------------------------------------------------ bhavcopy
def bhavcopy(d: date, series_prefix: str | None = None) -> pd.DataFrame:
    """Official end-of-day CM prices for one trading day. Empty if NSE has no file (holiday).

    Past days never change, so they are cached forever; series_prefix='N' keeps only bonds.
    """
    tag = series_prefix or "ALL"
    path = CACHE / "bhav" / f"{d:%Y%m%d}_{tag}.csv"
    miss = path.with_suffix(".none")
    if path.exists():
        return pd.read_csv(path, dtype=str)
    if miss.exists() and (d < date.today() - timedelta(days=3) or _fresh(miss, 3 * 3600)):
        return pd.DataFrame()
    r = _get(BHAV_URL.format(d=d.strftime("%Y%m%d")))
    path.parent.mkdir(parents=True, exist_ok=True)
    if r is None:
        miss.write_text("")
        return pd.DataFrame()
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
        df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), dtype=str)
    except Exception as exc:
        log.warning("bad bhavcopy %s: %s", d, exc)
        return pd.DataFrame()
    df = df[[c for c in BHAV_KEEP if c in df.columns]]
    if series_prefix:
        df = df[df["SctySrs"].fillna("").str.startswith(series_prefix)]
    df.to_csv(path, index=False)
    return df


def bhavcopy_history(days_back: int = 400, series_prefix: str = "N") -> pd.DataFrame:
    """Concatenated bhavcopies for every weekday in the window (holidays skipped)."""
    today = date.today()
    days = [today - timedelta(days=i) for i in range(days_back) if (today - timedelta(days=i)).weekday() < 5]
    with ThreadPoolExecutor(max_workers=6) as pool:
        frames = list(pool.map(lambda d: bhavcopy(d, series_prefix), days))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["TradDt"] = pd.to_datetime(out["TradDt"])
    for c in ("ClsPric", "LastPric", "PrvsClsgPric", "TtlTradgVol", "TtlTrfVal", "TtlNbOfTxsExctd"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.sort_values("TradDt").reset_index(drop=True)


def latest_bhavcopy_date(history: pd.DataFrame) -> date | None:
    return None if history.empty else history["TradDt"].max().date()


# ------------------------------------------------------------------ debt master
def debt_master() -> pd.DataFrame:
    """NSE's list of listed debt securities: SYMBOL, NAME OF COMPANY, SERIES, FACE VALUE,
    IP RATE (coupon %), REDEMPTION DATE … Cached for a day; last good copy used if NSE is down."""
    path = CACHE / "DEBT.csv"
    if not _fresh(path, 24 * 3600):
        r = _get(DEBT_MASTER_URL)
        if r is not None and len(r.content) > 1000:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
    if not path.exists():
        return pd.DataFrame()
    # Data rows end with a trailing comma (one more field than the header), so parse by hand.
    rows = list(csv.reader(io.StringIO(path.read_bytes().decode("latin-1"))))
    if not rows:
        return pd.DataFrame()
    head = [h.strip() for h in rows[0]]
    return pd.DataFrame([[c.strip() for c in r[:len(head)]] for r in rows[1:] if r], columns=head)


def debt_master_fetched_on() -> str | None:
    path = CACHE / "DEBT.csv"
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M") if path.exists() else None


# ------------------------------------------------------------------ live bond quotes
def live_bonds() -> tuple[pd.DataFrame, str | None]:
    """(quotes, NSE timestamp). Cached 10 minutes; ([], None) if NSE refuses."""
    path = CACHE / "live_bonds.json"
    if not _fresh(path, 600):
        r = _get(LIVE_BONDS_URL)
        if r is not None:
            try:
                j = r.json()
                if j.get("data"):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(j), encoding="utf-8")
            except ValueError:
                pass
    if not path.exists():
        return pd.DataFrame(), None
    j = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame(j.get("data") or []), j.get("timeStamp")


# ------------------------------------------------------------------ integrated filings (results)
def filings_index(symbol: str) -> list[dict]:
    """NSE integrated-filing records for a company (newest first). Cached 6 hours."""
    path = CACHE / "filings" / f"{symbol}.json"
    if not _fresh(path, 6 * 3600):
        r = _get(FILINGS_URL.format(s=requests.utils.quote(symbol)))
        if r is not None:
            try:
                data = r.json().get("data") or []
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data), encoding="utf-8")
            except ValueError:
                pass
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_text(url: str, cache_name: str) -> str | None:
    """Immutable documents (XBRL filings) are cached forever: a revision gets a new URL."""
    path = CACHE / "docs" / cache_name
    if path.exists():
        return path.read_text(encoding="utf-8")
    r = _get(url, timeout=30)
    if r is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(r.text, encoding="utf-8")
    return r.text


def parse_csv_rows(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text)))
