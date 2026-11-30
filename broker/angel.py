"""Angel One SmartAPI adapter (free API).

.env needs:
  ANGEL_API_KEY       - from https://smartapi.angelone.in  (create an app, type "Trading API")
  ANGEL_CLIENT_CODE   - your Angel One client ID
  ANGEL_PIN           - your 4-digit login PIN (MPIN)
  ANGEL_TOTP_SECRET   - the secret shown when enabling TOTP at https://smartapi.angelone.in/enable-totp

Login is done in code (client code + PIN + TOTP), so there is no daily browser step.

READ-ONLY: Angel One has no read-only key type (holdings need a "Trading API" key),
so read-only is enforced here instead: the SDK client is wrapped in `ReadOnlyAngel`,
which exposes only the read calls in READ_ONLY_CALLS. Order placement, modification,
cancellation, GTT rules, position conversion, TPIN/DIS etc. are unreachable from the app.
Quantities and average prices come from Angel One; prices are refreshed from
Yahoo Finance like the other brokers, with Angel's own LTP as the fallback.
"""
from __future__ import annotations

import os
import threading
import time

from .base import Broker, Holding
from .mock_zerodha import live_quotes

REQUIRED = ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET")
SESSION_TTL = 6 * 3600          # re-login well before Angel's token expiry
_lock = threading.Lock()
_session: dict = {"api": None, "at": 0.0}


class AngelNotConnected(RuntimeError):
    """Missing credentials or a failed Angel One login."""


READ_ONLY_CALLS = frozenset({"holding", "allholding", "position", "getProfile", "refresh_token"})


class ReadOnlyAngel:
    """Allowlist wrapper around SmartConnect: anything that is not a read call raises."""

    __slots__ = ("_get",)

    def __init__(self, api):
        def _get(name):  # the SDK client lives only in this closure, not as an attribute
            if name not in READ_ONLY_CALLS:
                raise PermissionError(f"Angel One access is read-only in this app; '{name}' is blocked.")
            return getattr(api, name)
        object.__setattr__(self, "_get", _get)

    def __getattr__(self, name):
        return object.__getattribute__(self, "_get")(name)

    def __setattr__(self, name, value):
        raise PermissionError("Angel One access is read-only in this app.")


def _bare(symbol: str) -> str:
    """'TATASTEEL-EQ' -> 'TATASTEEL' (Angel appends the NSE series)."""
    head, _, series = symbol.rpartition("-")
    return head if head and series in {"EQ", "BE", "BZ", "BL", "SM", "ST", "IL", "IQ", "RL"} else symbol


class AngelBroker(Broker):
    name = "Angel One (live)"

    def __init__(self):
        missing = [k for k in REQUIRED if not os.getenv(k)]
        if missing:
            raise AngelNotConnected(f"Angel One is not set up: add {', '.join(missing)} to .env (see broker/angel.py).")
        try:
            import pyotp  # noqa: F401
            from SmartApi import SmartConnect  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Install the SDK first: pip install smartapi-python pyotp") from exc

    @staticmethod
    def _login(fresh: bool = False):
        import pyotp
        from SmartApi import SmartConnect
        with _lock:
            if not fresh and _session["api"] and time.time() - _session["at"] < SESSION_TTL:
                return _session["api"]
            api = SmartConnect(api_key=os.environ["ANGEL_API_KEY"])
            totp = pyotp.TOTP(os.environ["ANGEL_TOTP_SECRET"].replace(" ", "")).now()
            res = api.generateSession(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], totp)
            if not res or not res.get("status"):
                msg = (res or {}).get("message") or "no response"
                raise AngelNotConnected(f"Angel One login failed: {msg}. Check ANGEL_* values in .env.")
            _session.update(api=ReadOnlyAngel(api), at=time.time())
            return _session["api"]

    def _raw_holdings(self) -> list[dict]:
        for attempt in (False, True):  # retry once with a fresh login if the token went stale
            res = self._login(fresh=attempt).holding()
            if res and res.get("status"):
                return res.get("data") or []
        raise AngelNotConnected(f"Angel One holdings request failed: {(res or {}).get('message')}")

    def profile(self) -> dict:
        api = self._login()
        return (api.getProfile(api.refresh_token) or {}).get("data") or {}

    def holdings(self) -> list[Holding]:
        rows = []
        for r in self._raw_holdings():
            qty = int(r.get("quantity") or 0) + int(r.get("t1quantity") or 0)
            if qty <= 0:
                continue
            rows.append((_bare(r["tradingsymbol"]), qty, r))
        quotes = live_quotes([s for s, _, _ in rows])
        out = []
        for sym, qty, r in rows:
            a_last = float(r.get("ltp") or 0)
            a_close = float(r.get("close") or 0) or a_last
            last, prev = quotes.get(sym, (a_last, a_close))
            out.append(Holding(
                tradingsymbol=sym,
                exchange=r.get("exchange") or "NSE",
                quantity=qty,
                average_price=float(r.get("averageprice") or 0),
                last_price=round(last, 2),
                close_price=round(prev, 2),
                product="CNC",
            ))
        return out
