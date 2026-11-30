"""Simulated Zerodha account.

Holdings are real NSE low-priced ("penny") stocks with made-up quantities and
average buy prices. The *live* price is fetched from the market so P&L moves
like a real account; if the market feed is unreachable we fall back to the
static snapshot below so the app still runs offline.
"""
from __future__ import annotations

import logging

from .base import Broker, Holding

log = logging.getLogger(__name__)

# symbol, quantity, average buy price (₹), offline fallback last price (₹)
SIMULATED_PORTFOLIO = [
    ("YESBANK",   2000, 21.40, 15.38),
    ("IDEA",      5000, 10.15, 12.26),
    ("SUZLON",     800, 54.30, 35.75),
    ("JPPOWER",   3000, 17.85, 13.42),
    ("RPOWER",    1000, 34.60, 18.28),
    ("SOUTHBANK", 1500, 38.90, 53.96),
    ("TRIDENT",   1200, 27.10, 23.79),
    ("HCC",       1500, 25.40, 17.52),
]


def live_quotes(symbols: list[str]) -> dict[str, tuple[float, float]]:
    """Return {symbol: (last_price, previous_close)} for NSE symbols from Yahoo Finance."""
    if not symbols:
        return {}
    try:
        import yfinance as yf

        tickers = [f"{s}.NS" for s in symbols]
        df = yf.download(tickers, period="5d", auto_adjust=False, progress=False, threads=True)["Close"]
        if hasattr(df, "to_frame") and not hasattr(df, "columns"):
            df = df.to_frame(tickers[0])
        df = df.ffill()
        out = {}
        for s, t in zip(symbols, tickers):
            if t not in df.columns:
                continue
            col = df[t].dropna()
            if len(col) >= 2:
                out[s] = (float(col.iloc[-1]), float(col.iloc[-2]))
        return out
    except Exception as exc:  # network down, Yahoo hiccup, etc.
        log.warning("Live quotes unavailable: %s", exc)
        return {}


class MockZerodhaBroker(Broker):
    name = "Zerodha (evaluation portfolio)"

    def __init__(self, live_prices: bool = True):
        self.live_prices = live_prices

    def is_simulated(self) -> bool:
        return True

    def _live_quotes(self, symbols: list[str]) -> dict[str, tuple[float, float]]:
        return live_quotes(symbols)

    def holdings(self) -> list[Holding]:
        symbols = [row[0] for row in SIMULATED_PORTFOLIO]
        quotes = self._live_quotes(symbols) if self.live_prices else {}
        result = []
        for sym, qty, avg, fallback in SIMULATED_PORTFOLIO:
            last, prev = quotes.get(sym, (fallback, fallback))
            result.append(
                Holding(
                    tradingsymbol=sym,
                    exchange="NSE",
                    quantity=qty,
                    average_price=avg,
                    last_price=round(last, 2),
                    close_price=round(prev, 2),
                )
            )
        return result
