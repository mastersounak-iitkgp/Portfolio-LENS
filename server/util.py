"""Small helpers for the API: a thread-safe TTL cache, JSON cleaning and number formatting."""
from __future__ import annotations

import datetime as dt
import functools
import math
import threading
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ cache
_REGISTRY: list["_TTLCache"] = []


class _TTLCache:
    def __init__(self, fn: Callable, ttl: float, keep: Callable[[Any], bool] | None = None):
        self.fn, self.ttl, self.keep = fn, ttl, keep
        self.store: dict[Any, tuple[float, Any]] = {}
        self.locks: dict[Any, threading.Lock] = {}
        self.guard = threading.Lock()
        functools.update_wrapper(self, fn)
        _REGISTRY.append(self)

    def __call__(self, *args, **kwargs):
        key = (args, tuple(sorted(kwargs.items())))
        hit = self.store.get(key)
        if hit and time.time() - hit[0] < self.ttl:
            return hit[1]
        with self.guard:
            lock = self.locks.setdefault(key, threading.Lock())
        with lock:  # one computation per key; concurrent callers wait for it
            hit = self.store.get(key)
            if hit and time.time() - hit[0] < self.ttl:
                return hit[1]
            val = self.fn(*args, **kwargs)
            if self.keep is None or self.keep(val):  # don't pin a failed fetch for the whole TTL
                self.store[key] = (time.time(), val)
            return val

    def clear(self):
        self.store.clear()


def ttl_cache(seconds: float, keep: Callable[[Any], bool] | None = None):
    """Cache results for `seconds`. If `keep` is given, only results it approves are cached."""
    return lambda fn: _TTLCache(fn, seconds, keep)


def clear_all_caches():
    for c in _REGISTRY:
        c.clear()


# ------------------------------------------------------------------ JSON cleaning
def clean(o: Any) -> Any:
    """Make anything coming out of pandas/numpy JSON-safe (NaN/inf -> None)."""
    if o is None or isinstance(o, (str, bool)):
        return o
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, pd.Timestamp):
        return None if pd.isna(o) else o.isoformat()
    if isinstance(o, (dt.datetime, dt.date)):
        return o.isoformat()
    if isinstance(o, pd.DataFrame):
        return [clean(r) for r in o.to_dict("records")]
    if isinstance(o, pd.Series):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, dict):
        return {("|".join(map(str, k)) if isinstance(k, tuple) else str(k)): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean(v) for v in o]
    if o is pd.NaT:
        return None
    try:
        if pd.isna(o):
            return None
    except (TypeError, ValueError):
        pass
    return str(o)


def ok(x) -> bool:
    if x is None:
        return False
    try:
        return not pd.isna(x)
    except (TypeError, ValueError):
        return True


def series_points(s: pd.Series, decimals: int = 2) -> list[dict]:
    s = s.dropna()
    return [{"d": i.strftime("%Y-%m-%d"), "v": round(float(v), decimals)} for i, v in s.items()]


# ------------------------------------------------------------------ formatting (mirrors app.py)
def inr(x, decimals: int = 0) -> str:
    if not ok(x):
        return "—"
    neg = x < 0
    x = abs(x)
    whole, frac = f"{x:.{decimals}f}".split(".") if decimals else (f"{x:.0f}", "")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    s = f"₹{whole}" + (f".{frac}" if frac else "")
    return f"-{s}" if neg else s


def crore(x) -> str:
    if not ok(x):
        return "—"
    if x >= 1e5:
        return f"₹{x / 1e5:,.2f} lakh cr"
    return f"₹{x:,.0f} cr"


def pct(x, d=1, sign=True) -> str:
    if not ok(x):
        return "—"
    return f"{x:+.{d}f}%" if sign else f"{x:.{d}f}%"


def num(x, d=1, suffix="") -> str:
    return "—" if not ok(x) else f"{x:.{d}f}{suffix}"


def check_text(result: dict | None) -> dict | None:
    """Fact-check result as plain text (no icons) plus a status the UI can colour."""
    if not result:
        return None
    n, bad = result["checked"], list(dict.fromkeys(result["unverified"]))
    if n == 0:
        return {"status": "none", "text": "Fact-check: no numbers to check.", "unverified": []}
    if not bad:
        return {"status": "ok", "text": f"Fact-check: all {n} numbers match the dashboard data.", "unverified": []}
    return {"status": "warn", "text": f"Fact-check: {n - len(bad)} of {n} numbers match the dashboard data. "
                                      f"Could not verify: {', '.join(bad)}.", "unverified": bad}
