"""Real Zerodha Kite Connect adapter.

Setup (already done for this project):
  * KITE_API_KEY / KITE_API_SECRET in .env (app at https://developers.kite.trade).
  * Redirect URL http://127.0.0.1:8000/callback -> server/api.py saves KITE_ACCESS_TOKEN.

Daily: open http://127.0.0.1:8000/api/kite/login (or `python scripts/kite_login.py`).
Kite access tokens expire every day at ~6 AM.

Holdings (symbols, quantities, average prices) come from your Zerodha account.
Prices come from Yahoo Finance, because the free "Personal" Kite plan has no
market data. The returned objects match the simulated broker's, so nothing else
in the app has to change.
"""
from __future__ import annotations

import os
import re

from .base import Broker, Holding
from .mock_zerodha import live_quotes

LOGIN_HINT = "Open http://127.0.0.1:8000/api/kite/login to log in to Zerodha (needed once a day)."
# Kite appends the NSE series to some symbols (e.g. "IDEA-BE"); Yahoo wants the bare symbol.
_SERIES = re.compile(r"-(BE|BZ|BL|SM|ST|IL|IQ|RL|GB|GS)$")


class KiteNotConnected(RuntimeError):
    """No valid access token: the user must log in to Kite (again)."""


class KiteBroker(Broker):
    name = "Zerodha Kite (live)"

    def __init__(self, api_key: str | None = None, access_token: str | None = None):
        self.api_key = api_key or os.getenv("KITE_API_KEY")
        self.access_token = access_token or os.getenv("KITE_ACCESS_TOKEN")
        if not self.api_key:
            raise KiteNotConnected("KITE_API_KEY is missing from .env.")
        if not self.access_token:
            raise KiteNotConnected(f"Not connected to Zerodha yet. {LOGIN_HINT}")
        try:
            from kiteconnect import KiteConnect
        except ImportError as exc:
            raise RuntimeError("Install the Kite SDK first: pip install kiteconnect") from exc
        self._kite = KiteConnect(api_key=self.api_key)
        self._kite.set_access_token(self.access_token)

    @staticmethod
    def login_url(api_key: str) -> str:
        from kiteconnect import KiteConnect
        return KiteConnect(api_key=api_key).login_url()

    @staticmethod
    def exchange_request_token(api_key: str, api_secret: str, request_token: str) -> str:
        """Swap the request_token from the login redirect for an access token."""
        from kiteconnect import KiteConnect
        data = KiteConnect(api_key=api_key).generate_session(request_token, api_secret=api_secret)
        return data["access_token"]

    def _raw_holdings(self) -> list[dict]:
        from kiteconnect.exceptions import PermissionException, TokenException
        try:
            return self._kite.holdings()
        except (TokenException, PermissionException) as exc:
            raise KiteNotConnected(f"Zerodha login has expired ({exc}). {LOGIN_HINT}") from exc

    def _raw_positions(self) -> list[dict]:
        """Today's delivery (CNC) buys sit in positions until settlement (T+1), not in holdings."""
        from kiteconnect.exceptions import PermissionException, TokenException
        try:
            return self._kite.positions().get("net", [])
        except (TokenException, PermissionException) as exc:
            raise KiteNotConnected(f"Zerodha login has expired ({exc}). {LOGIN_HINT}") from exc

    def holdings(self) -> list[Holding]:
        # symbol -> [qty, cost, kite_last, kite_close, exchange]
        merged: dict[str, list] = {}

        def add(sym, qty, avg, r):
            m = merged.setdefault(sym, [0, 0.0, 0.0, 0.0, r.get("exchange", "NSE")])
            m[0] += qty
            m[1] += qty * avg
            m[2] = float(r.get("last_price") or 0) or m[2]
            m[3] = float(r.get("close_price") or 0) or m[3]

        for r in self._raw_holdings():
            qty = int(r.get("quantity", 0)) + int(r.get("t1_quantity", 0))
            if qty > 0:
                add(_SERIES.sub("", r["tradingsymbol"]), qty, float(r["average_price"]), r)
        for r in self._raw_positions():
            # only delivery positions that are still open long (intraday MIS trades are not holdings)
            if r.get("product") != "CNC" or int(r.get("quantity", 0)) <= 0:
                continue
            add(_SERIES.sub("", r["tradingsymbol"]), int(r["quantity"]), float(r["average_price"]), r)

        missing = [s for s, m in merged.items() if not m[2] or not m[3]]
        quotes = live_quotes(missing) if missing else {}
        out = []
        for sym, (qty, cost, kite_last, kite_close, exch) in merged.items():
            # Zerodha's own prices first, so the app shows exactly what Kite shows; Yahoo only fills gaps
            y_last, y_prev = quotes.get(sym, (kite_last, kite_close))
            last = kite_last or y_last
            prev = kite_close or y_prev or last
            out.append(Holding(
                tradingsymbol=sym,
                exchange=exch,
                quantity=qty,
                average_price=round(cost / qty, 4),
                last_price=round(last, 2),
                close_price=round(prev, 2),
                product="CNC",
            ))
        return out
