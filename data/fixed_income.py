"""Exchange-traded fixed-income alternatives (debt ETFs on NSE).

Unlike the tax-free bonds file, these trade every day, so their return and risk
are MEASURED from real NSE prices exactly like a stock's. The list below is
only a candidate list: every symbol is checked live and silently dropped if
Yahoo has no recent price history for it (e.g. a matured Bharat Bond ETF).
The LLM peer search can add more candidates at run time.
"""
from __future__ import annotations

DEBT_ETF_CANDIDATES: dict[str, str] = {
    "EBBETF0430": "Bharat Bond ETF Apr-2030 (AAA PSU bonds)",
    "EBBETF0431": "Bharat Bond ETF Apr-2031 (AAA PSU bonds)",
    "EBBETF0432": "Bharat Bond ETF Apr-2032 (AAA PSU bonds)",
    "EBBETF0433": "Bharat Bond ETF Apr-2033 (AAA PSU bonds)",
    "GILT5YBEES": "Nippon 5-yr Gilt ETF (govt bonds)",
    "LTGILTBEES": "Nippon long-term Gilt ETF (govt bonds)",
    "GSEC10IETF": "ICICI 10-yr G-Sec ETF (govt bonds)",
    "SETF10GILT": "SBI 10-yr Gilt ETF (govt bonds)",
    "LIQUIDCASE": "Zerodha Liquid ETF (overnight money market)",
# (LIQUIDBEES is left out on purpose: it pays its income as extra units, so its
#  price never moves and a price-based return would wrongly show 0%.)
}

# Minimum trading days of history for an ETF to be included.
MIN_DAYS = 200
