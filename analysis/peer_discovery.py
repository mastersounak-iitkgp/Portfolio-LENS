"""Find real peer companies for ANY NSE stock. Nothing here depends on one source.

Candidates come from four independent sources and are merged:

  1. NSE's own industry classification (NIFTY Total Market + Microcap lists).
  2. Yahoo Finance's finer industry/sector, used to keep only true look-alikes
     out of the broad NSE industry (e.g. "Banks - Regional" out of
     "Financial Services").
  3. An LLM with LIVE WEB SEARCH (Groq gpt-oss + browser_search): it reads the
     web for the company's business segments and its listed competitors, and
     also suggests exchange-traded debt alternatives. If web search is
     unavailable it falls back to the LLM's own knowledge, and then to (1, 2, 4).
  4. The curated map in data/peers.py.

Every candidate the LLM gives is VALIDATED: the ticker must exist in NSE's list
of listed equities (a wrong ticker is matched by company name), and later must
have real price history. Anything that fails is dropped and logged, never shown.

LLM results are cached on disk for 7 days per stock (web search takes ~30-60 s).
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from pathlib import Path

import llm
from data import universe
from data.fixed_income import DEBT_ETF_CANDIDATES
from data.peers import PEER_GROUPS, group_for

log = logging.getLogger(__name__)

CACHE = Path(__file__).resolve().parent.parent / "data" / "cache" / "peers"
LLM_TTL_S = 7 * 24 * 3600
MAX_INDUSTRY_CANDIDATES = 60   # cap on how many same-NSE-industry stocks we fetch fundamentals for

SYSTEM = """You are an Indian equity research assistant. Use web search to find facts; do not guess.
Return ONLY a JSON object, no prose, no markdown fences."""

PROMPT = """Company: {name} (NSE: {symbol}). Sector: {sector}. Industry: {industry}.
Business summary (from Yahoo Finance): {summary}

Search the web (screener.in peer tables, moneycontrol, NSE, annual reports, brokerage notes) and return:
{{
  "business": "one sentence on what the company actually does",
  "segments": ["main business segments"],
  "peers": [
    {{"symbol": "exact NSE ticker", "name": "company name", "segment": "which segment they compete in",
      "why": "short factual reason they are a peer"}}
  ],
  "debt_etfs": [{{"symbol": "NSE ticker of a debt / gilt / Bharat Bond ETF", "name": "..."}}]
}}
Rules: 8-14 peers, all listed on NSE (mainboard). A peer SELLS THE SAME KIND OF PRODUCT OR SERVICE
to the same kind of customer. Do NOT include customers, suppliers, lenders, financiers, parent/group
companies or project developers that merely buy from {symbol}. Include direct competitors in each main segment,
the segment leaders, and similar-sized rivals. Use exact NSE tickers (e.g. HINDPETRO not HPCL,
BPCL, IOC, M&M). Never include {symbol} itself. Only include companies you found evidence for."""


def _cache_path(symbol: str) -> Path:
    return CACHE / f"{re.sub(r'[^A-Za-z0-9_&-]', '_', symbol)}.json"


def _norm_name(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(limited|ltd|the|india|of|and|corporation|corp|company|co|industries|inc)\b", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def resolve_symbol(symbol: str | None, name: str | None) -> str | None:
    """Map an LLM-provided ticker/name to a real NSE symbol, or None."""
    listed = universe.all_listed()
    if listed.empty:
        return universe.normalize(symbol) if symbol else None
    syms = set(listed["symbol"])
    if symbol:
        s = universe.normalize(symbol)
        if s in syms:
            return s
    if name:
        target = _norm_name(name)
        if not target:
            return None
        names = listed.assign(n=listed["name"].map(_norm_name))
        exact = names[names["n"] == target]
        if not exact.empty:
            return exact.iloc[0]["symbol"]
        first = target.split()[0]
        if len(first) >= 4:
            starts = names[names["n"].str.startswith(target)]
            if len(starts) == 1:
                return starts.iloc[0]["symbol"]
    return None


def _ask_llm(symbol: str, info: dict, use_web: bool) -> dict:
    """LLM peer list (cached). Returns {} on any failure; failure reason in '_error'."""
    path = _cache_path(symbol)
    if path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            age = time.time() - path.stat().st_mtime
            # Results from the strongest model keep 7 days; fallback-model or no-web results only
            # 1 day, so a later run upgrades them once Groq's daily token quota resets.
            best = cached.get("_mode") == "web" and cached.get("_model") == llm.SEARCH_MODELS[0]
            ttl = LLM_TTL_S if best else 24 * 3600
            if age < ttl and (cached.get("_mode") == "web" or not use_web):
                return cached
            stale = cached
        except Exception:
            stale = None
    else:
        stale = None
    if not llm.is_configured():
        return {"_error": "GROQ_API_KEY not set — LLM peer search skipped"}
    prompt = PROMPT.format(symbol=symbol, name=info.get("longName") or symbol,
                           sector=info.get("sector") or "?", industry=info.get("industry") or "?",
                           summary=(info.get("longBusinessSummary") or "n/a")[:1200])
    out: dict = {}
    errors = []
    if use_web:
        try:
            data, model, queries = llm.search_json(SYSTEM, prompt)
            out = data | {"_mode": "web", "_model": model, "_queries": queries}
        except llm.LLMError as exc:
            errors.append(f"web search failed: {exc}")
    if not out:
        try:
            data, model = llm.complete_json(SYSTEM.replace("Use web search to find facts; do not guess.",
                                                           "Only name companies you are sure about."), prompt)
            out = data | {"_mode": "knowledge", "_model": model, "_queries": []}
        except llm.LLMError as exc:
            errors.append(f"LLM failed: {exc}")
            if stale:  # an older result beats none
                return stale | {"_errors": errors + [f"showing cached result from {stale.get('_fetched')}"]}
            return {"_error": "; ".join(errors)}
    out["_errors"] = errors
    out["_fetched"] = time.strftime("%Y-%m-%d %H:%M")
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return out


def candidates(symbol: str, info: dict, use_web: bool = True) -> dict:
    """Gather + validate peer candidates. Fundamentals/prices are fetched by the caller.

    Returns {
      candidates: {SYM: {"sources": [...], "why": str|None, "segment": str|None, "name": str|None}},
      debt_etfs: {SYM: name},
      llm: {mode, model, queries, business, segments, fetched, error},
      nse_industry: str|None, curated_group: str|None, dropped: [(raw, reason)],
    }
    """
    cands: dict[str, dict] = {}
    dropped: list[tuple[str, str]] = []

    def add(sym, source, why=None, segment=None, name=None):
        if not sym or sym == symbol:
            return
        c = cands.setdefault(sym, {"sources": [], "why": None, "segment": None, "name": None})
        if source not in c["sources"]:
            c["sources"].append(source)
        c["why"] = c["why"] or why
        c["segment"] = c["segment"] or segment
        c["name"] = c["name"] or name

    # 1) NSE industry
    nse_ind = universe.industry_of(symbol)
    for s in universe.same_industry(symbol, nse_ind)[:400]:
        add(s, "NSE industry")

    # 4) curated
    g = group_for(symbol, info.get("sector"))
    if g:
        for s in PEER_GROUPS[g]:
            add(s, "Curated list")

    # 3) LLM (+ web search)
    resp = _ask_llm(symbol, info, use_web)
    for p in resp.get("peers") or []:
        if not isinstance(p, dict):
            continue
        raw = p.get("symbol") or p.get("name") or "?"
        sym = resolve_symbol(p.get("symbol"), p.get("name"))
        if not sym:
            dropped.append((str(raw), "not found in NSE's list of listed companies"))
            continue
        add(sym, "AI web search" if resp.get("_mode") == "web" else "AI (no web)",
            why=p.get("why"), segment=p.get("segment"), name=p.get("name"))

    debt = dict(DEBT_ETF_CANDIDATES)
    for d in resp.get("debt_etfs") or []:
        if isinstance(d, dict) and d.get("symbol"):
            s = universe.normalize(d["symbol"])
            if s not in debt and universe.is_listed(s) is not False:
                debt[s] = d.get("name") or s

    return {
        "candidates": cands, "debt_etfs": debt, "nse_industry": nse_ind, "curated_group": g,
        "dropped": dropped,
        "llm": {"mode": resp.get("_mode"), "model": resp.get("_model"), "queries": resp.get("_queries") or [],
                "business": resp.get("business"), "segments": resp.get("segments") or [],
                "fetched": resp.get("_fetched"),
                "error": resp.get("_error") or "; ".join(resp.get("_errors") or []) or None},
    }


def shortlist_for_fetch(found: dict, symbol: str) -> list[str]:
    """Which candidates to fetch fundamentals for: all AI + curated ones, plus up to
    MAX_INDUSTRY_CANDIDATES from the broad NSE industry (index members first)."""
    c = found["candidates"]
    strong = [s for s, v in c.items() if set(v["sources"]) - {"NSE industry"}]
    broad = [s for s, v in c.items() if v["sources"] == ["NSE industry"]]
    return strong + broad[:MAX_INDUSTRY_CANDIDATES]


def select_peers(symbol: str, info: dict, found: dict, infos: dict[str, dict],
                 have_prices: set[str], max_peers: int = 15) -> tuple[list[str], dict[str, str]]:
    """Pick the final peer set. Returns (peers, reason_by_symbol).

    Keeps every validated AI/curated peer that has prices. Fills the rest from the
    NSE industry, preferring the same Yahoo industry, then the same sector, ranked
    by closeness in company size — plus the 3 biggest same-industry names (leaders).
    """
    c = found["candidates"]
    mine_ind, mine_sec = info.get("industry"), info.get("sector")
    mcap = info.get("marketCap") or 0
    reasons: dict[str, str] = {}
    for s, v in c.items():
        if s not in have_prices:
            if set(v["sources"]) - {"NSE industry"}:
                found["dropped"].append((s, "no price history on NSE/Yahoo"))
            continue
    strong = []
    for s, v in c.items():
        if s not in have_prices or not set(v["sources"]) - {"NSE industry"}:
            continue
        sec = (infos.get(s) or {}).get("sector")
        # Lenders are never business peers of a non-financial company (an LLM sometimes lists
        # the banks that finance a company as its "peers").
        if v["sources"] == [x for x in v["sources"] if x.startswith("AI")] and sec == "Financial Services"                 and mine_sec and mine_sec != "Financial Services":
            found["dropped"].append((s, f"AI listed it, but it is a financial company ({(infos.get(s) or {}).get('industry')}) "
                                        f"and {symbol} is not — likely a lender/financier, not a competitor"))
            continue
        strong.append(s)
    # AI peers first, then curated
    strong.sort(key=lambda s: (0 if any(x.startswith("AI") for x in c[s]["sources"]) else 1))
    for s in strong:
        v = c[s]
        reasons[s] = " + ".join(v["sources"]) + (f": {v['why']}" if v.get("why") else "")

    def size_gap(s):
        m = (infos.get(s) or {}).get("marketCap") or 0
        return abs(math.log(m) - math.log(mcap)) if m and mcap else 99

    pool = [s for s, v in c.items() if s in have_prices and s not in strong]
    same_ind = [s for s in pool if mine_ind and (infos.get(s) or {}).get("industry") == mine_ind]
    same_sec = [s for s in pool if s not in same_ind and mine_sec and (infos.get(s) or {}).get("sector") == mine_sec]
    leaders = sorted(same_ind, key=lambda s: -((infos.get(s) or {}).get("marketCap") or 0))[:3]
    for s in leaders:
        reasons.setdefault(s, f"NSE industry + same Yahoo industry ({mine_ind}) — one of its largest companies")
    for s in sorted(same_ind, key=size_gap):
        reasons.setdefault(s, f"NSE industry + same Yahoo industry ({mine_ind}), similar size")
    for s in sorted(same_sec, key=size_gap):
        reasons.setdefault(s, f"NSE industry + same sector ({mine_sec}), similar size")

    peers = list(reasons)[:max(max_peers, len(strong))]
    return peers, {s: reasons[s] for s in peers}


VERIFY_SYSTEM = """You check whether companies are genuine business peers (competitors) of a target company.
A peer sells the same kind of product or service. Customers, suppliers, lenders and unrelated companies
are NOT peers. Judge only from the descriptions given. Return JSON:
{"results": [{"symbol": "...", "keep": true, "reason": "short"}]}"""


def verify_uncertain(symbol: str, info: dict, found: dict, infos: dict[str, dict]) -> None:
    """Second check for AI-suggested peers that sit OUTSIDE the target's NSE industry and
    Yahoo sector (e.g. DMART for Reliance is fine — Reliance Retail — but an oil refiner
    for a wind-turbine maker is not). Uses each candidate's real Yahoo business summary.
    Drops failures in place (recorded in found['dropped']). Cached with the peer list."""
    c = found["candidates"]
    sec = info.get("sector")
    unsure = [s for s, v in c.items()
              if set(v["sources"]) & {"AI web search", "AI (no web)", "Curated list"} and "NSE industry" not in v["sources"]
              and (infos.get(s) or {}).get("sector") != sec]
    if not unsure or not llm.is_configured():
        return
    path = _cache_path(symbol)
    cached = {}
    try:
        cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except Exception:
        pass
    verdicts: dict = cached.get("_verified") or {}
    todo = [s for s in unsure if s not in verdicts]
    if todo:
        segs = ", ".join(found["llm"].get("segments") or []) or (info.get("industry") or "?")
        lines = [f"TARGET {symbol}: {info.get('longName')}. Segments: {segs}. "
                 f"{(info.get('longBusinessSummary') or '')[:500]}", "CANDIDATES:"]
        for s in todo:
            i = infos.get(s) or {}
            lines.append(f"- {s}: {i.get('longName') or s}; Yahoo industry {i.get('industry')}; "
                         f"{(i.get('longBusinessSummary') or 'no description')[:350]}")
        try:
            data, _ = llm.complete_json(VERIFY_SYSTEM, "\n".join(lines), 1500)
            for r in data.get("results") or []:
                if isinstance(r, dict) and r.get("symbol") in todo:
                    verdicts[r["symbol"]] = {"keep": bool(r.get("keep")), "reason": r.get("reason") or ""}
        except llm.LLMError as exc:
            log.info("peer verification skipped: %s", exc)
            return
        if cached:
            cached["_verified"] = verdicts
            try:
                path.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
    for s in unsure:
        v = verdicts.get(s)
        if v and not v["keep"]:
            found["dropped"].append((s, f"Suggested by {' + '.join(c[s]['sources'])}, but a check of its business description says it is "
                                        f"not a competitor: {v['reason']}"))
            del c[s]
        elif v:
            c[s]["sources"].append("verified vs business description")
