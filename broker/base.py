"""Broker abstraction.

Every broker adapter (simulated or real Zerodha Kite) returns holdings in the
same shape, so the rest of the app never needs to know where data came from.
The field names mirror Kite Connect's `kite.holdings()` response so swapping in
the real adapter is a one-line change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict


@dataclass
class Holding:
    tradingsymbol: str          # NSE symbol, e.g. "YESBANK"
    exchange: str               # "NSE"
    quantity: int
    average_price: float        # your average buy price (₹)
    last_price: float           # latest traded price (₹)
    close_price: float          # previous day's close (₹)
    product: str = "CNC"        # CNC = delivery holding

    @property
    def invested(self) -> float:
        return self.quantity * self.average_price

    @property
    def current_value(self) -> float:
        return self.quantity * self.last_price

    @property
    def pnl(self) -> float:
        return self.current_value - self.invested

    @property
    def pnl_pct(self) -> float:
        return (self.pnl / self.invested * 100) if self.invested else 0.0

    @property
    def day_change(self) -> float:
        return (self.last_price - self.close_price) * self.quantity

    @property
    def day_change_pct(self) -> float:
        return ((self.last_price / self.close_price) - 1) * 100 if self.close_price else 0.0

    @property
    def yf_symbol(self) -> str:
        suffix = ".NS" if self.exchange == "NSE" else ".BO"
        return f"{self.tradingsymbol}{suffix}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(
            invested=self.invested,
            current_value=self.current_value,
            pnl=self.pnl,
            pnl_pct=self.pnl_pct,
            day_change=self.day_change,
            day_change_pct=self.day_change_pct,
        )
        return d


class Broker(ABC):
    name: str = "broker"

    @abstractmethod
    def holdings(self) -> list[Holding]:
        """Return the user's current delivery holdings."""

    def is_simulated(self) -> bool:
        return False
