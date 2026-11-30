"""Hallucination guard for LLM output.

Every number an LLM writes (prices, %, ₹ amounts, ratios) is checked against
the numbers that were actually in the data we gave it. Numbers that can't be
traced back are reported so the UI can flag them.

Matching rules (deliberately simple and explainable):
  * UNITS must agree: a % claim only matches a % figure, a ₹/crore claim only a
    money figure, "2.4x" a ratio or plain number. (Without this, "ROE 18%"
    would wrongly match a ₹17.52 share price.)
  * a claim is verified if a source number of the same kind is within 2%
    (relative) or within the rounding of the claim ("52%" ↔ 52.3)
  * signs are ignored ("fell 38%" ↔ −38.6)
  * for % / "points" claims, the difference between two % figures ON THE SAME
    LINE of the source also counts ("lagged by 30 points" ↔ −38.6 and −8.6).
    Only same-line pairs: allowing every pair would make almost any number
    "verifiable" and the check meaningless.
  * years (1990-2100) and small counts (≤ 12, no unit) are skipped.
"""
from __future__ import annotations

import re
from bisect import bisect_left
from itertools import combinations

NUM_RE = re.compile(
    r"(?P<pre>₹|\brs\.?\s?|\binr\s?)?(?P<num>[-−+]?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|[-−+]?\d+(?:\.\d+)?)"
    r"\s?(?P<suf>%|percentage points?|pp\b|points?\b|x\b|×|crore\b|cr\b|lakh\b)?",
    re.IGNORECASE,
)


def _kind(pre: str | None, suf: str | None) -> str:
    s = (suf or "").lower()
    if s == "%":
        return "pct"
    if s.startswith(("percentage", "pp", "point")):
        return "points"
    if pre or s in ("crore", "cr", "lakh"):
        return "inr"
    if s in ("x", "×"):
        return "x"
    return "plain"


def extract_numbers(text: str) -> list[dict]:
    text = text.replace(" ", " ").replace("‑", "-").replace(" ", " ")
    out = []
    for m in NUM_RE.finditer(text):
        num = m.group("num")
        try:
            v = float(num.replace(",", "").replace("−", "-"))
        except ValueError:
            continue
        suf = (m.group("suf") or "").lower()
        out.append({"raw": m.group(0).strip(), "value": abs(v),
                    "kind": _kind(m.group("pre"), m.group("suf")),
                    "decimals": len(num.split(".")[1]) if "." in num else 0,
                    "scale": 1e5 if suf == "lakh" else 1e7 if suf in ("crore", "cr") else 1.0})
    return out


def _close(claim: float, src: float, decimals: int) -> bool:
    if abs(claim - src) <= 0.02 * max(abs(src), 1e-9):
        return True
    return abs(claim - src) <= (0.5 if decimals == 0 else 0.5 * 10 ** (-decimals) + 0.001)


def _near(v: float, arr: list[float], decimals: int) -> bool:
    i = bisect_left(arr, v)
    return any(_close(v, arr[j], decimals) for j in range(max(0, i - 2), min(len(arr), i + 2)))


# which source kinds may support a claim of each kind
COMPATIBLE = {
    "pct": ("pct",),
    "points": ("pct", "points"),
    "inr": ("inr", "plain"),
    "x": ("x", "plain"),
    "plain": ("pct", "points", "inr", "x", "plain"),
}


def verify(llm_text: str, source_text: str) -> dict:
    """Returns {verified: [...], unverified: [...], checked: n}."""
    pools: dict[str, set] = {k: set() for k in ("pct", "points", "inr", "x", "plain")}
    pct_diffs: set = set()
    for line in source_text.splitlines():
        nums = extract_numbers(line)
        for n in nums:
            # money is pooled in actual rupees, so "Rs 3,512 crore" and "₹145" can never support each other
            pools[n["kind"]].add(n["value"] * n["scale"] if n["kind"] == "inr" else n["value"])
        pcts = sorted({n["value"] for n in nums if n["kind"] == "pct"})
        signed = [float(n["raw"].replace("%", "").replace("+", "").replace("−", "-").strip() or 0)
                  for n in extract_numbers(line) if n["kind"] == "pct" and n["raw"].rstrip("%").strip()
                  .lstrip("+-−").replace(".", "", 1).isdigit()]
        for a, b in combinations(sorted(set(signed))[:30], 2):
            pct_diffs.add(abs(a - b))
        for a, b in combinations(pcts[:30], 2):
            pct_diffs.add(abs(a - b))
    sorted_pools = {k: sorted(v) for k, v in pools.items()}
    diffs = sorted(pct_diffs)

    verified, unverified = [], []
    for n in extract_numbers(llm_text):
        v, kind, dec = n["value"], n["kind"], n["decimals"]
        if kind == "plain" and float(v).is_integer() and (1990 <= v <= 2100 or v <= 12):
            continue  # a year or a small count
        if n["scale"] != 1:
            # "₹3.15 lakh" ↔ ₹3,14,582; "₹145 crore" must NOT match ₹145: compare in rupees only
            ok = _near(v * n["scale"], sorted_pools["inr"], 6)
        else:
            ok = any(_near(v, sorted_pools[k], dec) for k in COMPATIBLE[kind])
        if not ok and kind in ("pct", "points"):
            ok = _near(v, diffs, dec)
        (verified if ok else unverified).append(n["raw"])
    return {"verified": verified, "unverified": unverified, "checked": len(verified) + len(unverified)}


def badge(result: dict) -> str:
    n, bad = result["checked"], result["unverified"]
    if n == 0:
        return "ℹ️ Fact-check: no numbers to check in this answer."
    if not bad:
        return f"✅ Fact-check: all {n} numbers in this answer match the dashboard data."
    return (f"⚠️ Fact-check: {n - len(bad)} of {n} numbers match the dashboard data. "
            f"Couldn't verify: {', '.join(dict.fromkeys(bad))} — treat these with caution.")


def recite(text: str, cites: list[str], facts: dict[str, str], whole_source: str) -> tuple[list[str] | None, bool]:
    """Per-point citation check: every number in `text` must be backed by a fact the point cites.

    * Number not in the cited facts but in another fact  -> that fact's ID is added (citation corrected).
    * Number in no fact but elsewhere in the source data -> kept (e.g. the position/score header).
    * Number found nowhere                                -> None: the point must be dropped.
    Returns (cites or None, corrected?).
    """
    cites = list(dict.fromkeys(cites))
    corrected = False
    cited_src = "\n".join(facts[c] for c in cites if c in facts)
    for raw in verify(text, cited_src)["unverified"]:
        claim = raw
        home = next((fid for fid, ftxt in facts.items() if not verify(claim, ftxt)["unverified"]), None)
        if home:
            if home not in cites:
                cites.append(home)
                corrected = True
        elif verify(claim, whole_source)["unverified"]:
            return None, corrected
    return cites, corrected
