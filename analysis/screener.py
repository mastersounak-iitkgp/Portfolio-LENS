"""Stock screener over the NSE universe.

Filtering is 100% deterministic code. The LLM is used only to TRANSLATE a plain
English request ("cheap profitable banks with low debt") into a filter spec,
which is validated against the known field list before it is applied, and is
shown back to the user so they can see exactly what was run.
"""
from __future__ import annotations

import pandas as pd

import llm

from .peer_analysis import ALL_METRICS

OPS = {">": "gt", ">=": "ge", "<": "lt", "<=": "le", "=": "eq", "between": "between"}
FIELDS = {c: lab for c, (lab, *_r) in ALL_METRICS.items()}
FIELDS |= {"peer_score": "Overall score (0-100, vs screened set)"}


def apply(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = df.copy()
    inds = spec.get("industries") or []
    if inds and "nse_industry" in out:
        out = out[out["nse_industry"].isin(inds)]
    for f in spec.get("filters") or []:
        col, op, val = f.get("field"), f.get("op"), f.get("value")
        if col not in out.columns or op not in OPS:
            continue
        s = pd.to_numeric(out[col], errors="coerce")
        try:
            if op == "between":
                lo, hi = (float(v) for v in val)
                out = out[(s >= lo) & (s <= hi)]
            else:
                v = float(val)
                mask = {">": s > v, ">=": s >= v, "<": s < v, "<=": s <= v, "=": s == v}[op]
                out = out[mask]
        except (TypeError, ValueError):
            continue
    sort_by = spec.get("sort_by")
    if sort_by in out.columns:
        out = out.sort_values(sort_by, ascending=bool(spec.get("ascending", False)), na_position="last")
    lim = spec.get("limit")
    if isinstance(lim, (int, float)) and lim > 0:
        out = out.head(int(lim))
    return out


def describe(spec: dict) -> str:
    bits = []
    if spec.get("industries"):
        bits.append("industry ∈ " + ", ".join(spec["industries"]))
    for f in spec.get("filters") or []:
        lab = FIELDS.get(f.get("field"), f.get("field"))
        v = f.get("value")
        bits.append(f"{lab} between {v[0]} and {v[1]}" if f.get("op") == "between" else f"{lab} {f.get('op')} {v}")
    if spec.get("sort_by"):
        bits.append(f"sorted by {FIELDS.get(spec['sort_by'], spec['sort_by'])} "
                    f"({'low→high' if spec.get('ascending') else 'high→low'})")
    if spec.get("limit"):
        bits.append(f"top {spec['limit']}")
    return " · ".join(bits) or "no filters"


SYSTEM = """You convert a stock-screening request for Indian (NSE) stocks into a JSON filter spec.
Use ONLY these fields (key: meaning):
{fields}
Industries (NSE classification) you may use: {industries}
Operators: ">", ">=", "<", "<=", "=", "between" (value = [low, high]).
Units: percentages are plain percent numbers (ROE 15 means 15%), market cap is in ₹ crore,
debt/equity is a ratio (0.5), volatility is % a year.
Typical meanings: "cheap" -> P/E below ~20 or P/B below ~2; "profitable" -> ROE > 15;
"low debt" -> Debt/Equity < 0.5; "large cap" -> market cap > 20000 crore (₹2 lakh crore+ is mega);
"small cap" -> < 5000 crore; "low risk" -> Volatility 1Y % < 25; "momentum" -> 6M or 1Y return high.
Return JSON: {{"industries": [...], "filters": [{{"field": "...", "op": "...", "value": ...}}],
"sort_by": "field", "ascending": false, "limit": 25, "explanation": "one sentence"}}"""


def nl_to_spec(query: str, industries: list[str]) -> tuple[dict, str]:
    """Plain English -> validated spec. Returns (spec, model). Raises llm.LLMError."""
    fields = "\n".join(f"{k}: {v}" for k, v in FIELDS.items())
    data, model = llm.complete_json(SYSTEM.format(fields=fields, industries=", ".join(industries)), query, 1500)
    spec = {
        "industries": [i for i in data.get("industries") or [] if i in industries],
        "filters": [f for f in data.get("filters") or []
                    if isinstance(f, dict) and f.get("field") in FIELDS and f.get("op") in OPS],
        "sort_by": data.get("sort_by") if data.get("sort_by") in FIELDS else None,
        "ascending": bool(data.get("ascending", False)),
        "limit": data.get("limit") if isinstance(data.get("limit"), int) else 25,
        "explanation": data.get("explanation") or "",
    }
    return spec, model
