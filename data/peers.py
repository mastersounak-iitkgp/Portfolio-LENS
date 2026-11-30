"""Peer universe.

Free data feeds don't publish a reliable "similar companies" list for Indian
stocks, so we keep a curated map of NSE businesses that compete in the same
space. Add to it freely — a symbol can be in several groups.
"""
from __future__ import annotations

PEER_GROUPS: dict[str, list[str]] = {
    "Banks": [
        "YESBANK", "SOUTHBANK", "IDFCFIRSTB", "UCOBANK", "CENTRALBK", "IOB",
        "BANKBARODA", "PNB", "CANBK", "FEDERALBNK", "KTKBANK", "HDFCBANK", "ICICIBANK",
    ],
    "Telecom": ["IDEA", "BHARTIARTL", "TATACOMM", "MTNL", "HFCL", "TEJASNET"],
    "Renewable energy & equipment": [
        "SUZLON", "INOXWIND", "BHEL", "IREDA", "NHPC", "SJVN", "TATAPOWER", "ADANIGREEN",
    ],
    "Power utilities": [
        "JPPOWER", "RPOWER", "NHPC", "SJVN", "TATAPOWER", "NTPC", "POWERGRID",
        "TORNTPOWER", "ADANIPOWER", "JSWENERGY", "CESC",
    ],
    "Textiles": ["TRIDENT", "WELSPUNLIV", "VTL", "ARVIND", "KPRMILL", "NITINSPIN", "GOKEX"],
    "Construction & infra": [
        "HCC", "IRB", "NCC", "NBCC", "KEC", "ENGINERSIN", "PNCINFRA", "LT", "IRCON", "RVNL",
    ],
    "IT services": ["INFY", "TCS", "WIPRO", "HCLTECH", "TECHM", "LTIM", "MPHASIS", "PERSISTENT"],
    "FMCG": ["ITC", "HINDUNILVR", "NESTLEIND", "BRITANNIA", "DABUR", "MARICO", "TATACONSUM", "GODREJCP"],
}

# Where a stock sits when it appears in more than one group.
PRIMARY_GROUP = {
    "SUZLON": "Renewable energy & equipment",
    "NHPC": "Power utilities",
    "SJVN": "Power utilities",
    "TATAPOWER": "Power utilities",
}

# Fallback: map a Yahoo sector to one of our groups for stocks not listed above.
SECTOR_TO_GROUP = {
    "Financial Services": "Banks",
    "Communication Services": "Telecom",
    "Utilities": "Power utilities",
    "Industrials": "Construction & infra",
    "Consumer Cyclical": "Textiles",
    "Technology": "IT services",
    "Consumer Defensive": "FMCG",
}


def group_for(symbol: str, sector: str | None = None) -> str | None:
    if symbol in PRIMARY_GROUP:
        return PRIMARY_GROUP[symbol]
    for g, members in PEER_GROUPS.items():
        if symbol in members:
            return g
    if sector:
        return SECTOR_TO_GROUP.get(sector)
    return None


def peers_for(symbol: str, sector: str | None = None) -> tuple[str | None, list[str]]:
    g = group_for(symbol, sector)
    if not g:
        return None, []
    return g, [s for s in PEER_GROUPS[g] if s != symbol]
