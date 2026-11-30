"""AI analyst second opinion + the rule that turns two opinions into one decision.

The scorecard (recommendation.py) is transparent and repeatable but rigid.
The LLM reads the SAME evidence holistically — it can notice things like "the
big profit jump came from a one-off gain" that fixed rules miss.

Anti-hallucination measures
  1. The LLM only sees numbered evidence (E1, E2, ...) built from real data.
  2. Every positive/negative point must cite evidence IDs. Points citing no or
     non-existent IDs are DROPPED before display.
  3. Every number in its text is fact-checked against the prompt
     (analysis/grounding.py); anything unverifiable is flagged in the UI.
  4. The final decision is a weighted, AI-led blend of the AI analyst and the scorecard (see combine()),
     and the AI can never flip a firm scorecard verdict to the opposite side.
"""
from __future__ import annotations

import re

import llm

from . import grounding

ACTIONS = ("BUY", "HOLD", "SELL")

SYSTEM = """You are a careful equity research analyst covering Indian (NSE) stocks, writing for a
retail investor who is NOT a finance professional.

You receive numbered evidence (E1, E2, ...) from news, official NSE filings, financial results, price action,
analysts, a rule-based scorecard, and a comparison with peer stocks and tax-free bonds. Each evidence line has
a sentiment label from FinBERT (a finance language model). FinBERT can misread phrasing, so judge the evidence
yourself — e.g. a one-off accounting gain is not real profit growth; a routine filing is not news.

STRICT RULES
- Use ONLY the evidence given. Never invent numbers, events, targets or facts.
- Every positive/negative point MUST cite the evidence IDs it is based on.
- Copy numbers exactly as they appear in the evidence (you may round). Do not compute new statistics.
- Name companies only as written in the evidence (ticker and/or given name); never guess a full name.
- Returns and volatility are trailing 12 months ("over the past year", never "YTD").
- If evidence is thin or conflicting, say so and lower your confidence.

Decide BUY (add more), HOLD (keep, don't add) or SELL (reduce/exit) for this investor, weighing risk vs
return and whether a peer or bond in the comparison is a clearly better use of the money.

Reply ONLY with a JSON object:
{
 "action": "BUY" | "HOLD" | "SELL",
 "confidence": "High" | "Medium" | "Low",
 "summary": "2-3 plain-English sentences explaining the call",
 "positives": [{"point": "short point", "evidence": ["E1", "E4"]}],
 "negatives": [{"point": "short point", "evidence": ["E2"]}],
 "better_alternative": "name of a peer/bond from the comparison that looks better, or empty string",
 "watch": "one thing to watch that could change the call"
}
Give at most 3 positives and 3 negatives."""


def build_prompt(symbol: str, name: str, position: dict | None, verdict, sent: dict,
                 comparison_lines: list[str] | None = None) -> tuple[str, set[str]]:
    lines = [f"STOCK: {symbol} — {name}"]
    ids: set[str] = set()
    n = 0

    def ev(text: str) -> None:
        nonlocal n
        n += 1
        ids.add(f"E{n}")
        lines.append(f"E{n}. {text}")

    if position:
        lines.append(f"\nPOSITION: {position['quantity']} shares, avg buy Rs {position['average_price']:.2f}, "
                     f"now Rs {position['last_price']:.2f}, P&L {position['pnl_pct']:+.1f}%")
    lines.append(f"\nSCORECARD: {verdict.action} ({verdict.score:.0f}/100)")
    for k, p in verdict.pillars.items():
        if p.score is not None:
            for _, t in p.reasons:
                ev(f"[scorecard:{k}] {t}")
    lines.append(f"\nFINBERT ALL-DATA SENTIMENT: {sent['label']} ({sent['score']:+.2f})")
    lines.append("\nEVIDENCE FROM DATA SOURCES:")
    per_src: dict[str, int] = {}
    for it in sent["items"]:
        if it["label"] == "Routine":
            continue
        cap = 12 if it["source"] == "news" else 8
        if per_src.get(it["source"], 0) >= cap:
            continue
        per_src[it["source"]] = per_src.get(it["source"], 0) + 1
        ev(f"[{it['source']}] [FinBERT: {it['label']}] {it['text']}" + (f" ({it['date']})" if it.get("date") else ""))
    if comparison_lines:
        lines.append("\nCOMPARISON WITH PEERS AND TAX-FREE BONDS (last 12 months):")
        for c in comparison_lines:
            ev(f"[comparison] {c}")
    return "\n".join(lines), ids


def _evidence_map(prompt: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in re.finditer(r"^(E\d+)\. (.*)$", prompt, flags=re.MULTILINE)}


def _clean_points(raw, valid_ids: set[str], prompt: str = "") -> tuple[list[dict], int, int]:
    """Keep only points that cite real evidence AND whose numbers are in the evidence they cite
    (citations are corrected when the number sits in a different evidence line; points with a
    number found nowhere are dropped). Returns (points, dropped, citations_corrected)."""
    kept, dropped, fixed = [], 0, 0
    facts = _evidence_map(prompt)
    for p in (raw or [])[:6]:
        if isinstance(p, str):  # model ignored the format -> no citation -> drop
            dropped += 1
            continue
        cites = [c.strip().upper() for c in (p.get("evidence") or []) if isinstance(c, str) and c.strip().upper() in valid_ids]
        text = str(p.get("point", "")).strip()
        if not (text and cites):
            dropped += 1
            continue
        if facts:
            cites, corrected = grounding.recite(text, cites, facts, prompt)
            if cites is None:
                dropped += 1
                continue
            fixed += corrected
        kept.append({"point": text, "evidence": cites})
    return kept[:3], dropped, fixed


def second_opinion(symbol: str, name: str, position: dict | None, verdict, sent: dict,
                   comparison_lines: list[str] | None = None) -> dict:
    """Validated analyst opinion. Raises llm.LLMError."""
    prompt, ids = build_prompt(symbol, name, position, verdict, sent, comparison_lines)
    data, model = llm.complete_json(SYSTEM, prompt)
    action = str(data.get("action", "")).upper().strip()
    if action not in ACTIONS:
        raise llm.LLMError(f"Unexpected action from model: {action!r}")
    positives, d1, f1 = _clean_points(data.get("positives"), ids, prompt)
    negatives, d2, f2 = _clean_points(data.get("negatives"), ids, prompt)
    summary = str(data.get("summary", "")).strip()
    watch = str(data.get("watch", "")).strip()
    alt = str(data.get("better_alternative", "") or "").strip()
    if alt and alt.split()[0].upper() not in prompt.upper():  # must be something we actually showed it
        alt = ""
    all_text = "\n".join([summary, watch, alt] + [p["point"] for p in positives + negatives])
    check = grounding.verify(all_text, prompt)
    return {
        "action": action,
        "confidence": str(data.get("confidence", "Medium")).title(),
        "summary": summary, "positives": positives, "negatives": negatives,
        "better_alternative": alt, "watch": watch, "model": model,
        "dropped_uncited": d1 + d2, "citations_corrected": f1 + f2, "fact_check": check, "evidence_text": prompt,
    }


def cited_text(ids: list[str], evidence_text: str) -> list[str]:
    """Look up the evidence lines an opinion cited (for 'show sources' in the UI)."""
    out = []
    for i in ids:
        m = re.search(rf"^{re.escape(i)}\. (.*)$", evidence_text, flags=re.MULTILINE)
        if m:
            out.append(f"{i}: {m.group(1)}")
    return out


# The AI analyst reasons over all the evidence plus the peer and bond comparison, so it leads the decision.
# The scorecard is narrower (FinBERT-family sentiment + fixed rules, no reasoning) but repeatable.
AI_SCORE = {"BUY": {"High": 85, "Medium": 75, "Low": 65}, "HOLD": {"High": 50, "Medium": 50, "Low": 50},
            "SELL": {"High": 15, "Medium": 25, "Low": 35}}
AI_WEIGHT = {"High": 0.65, "Medium": 0.60, "Low": 0.50}
BUY_AT, SELL_AT = 60.0, 40.0


def reliability(op: dict | None) -> float:
    """1.0 when every number the AI wrote was verified and no point was dropped; lower otherwise."""
    if not op:
        return 0.0
    fc = op.get("fact_check") or {}
    checked = len(fc.get("verified", [])) + len(fc.get("unverified", []))
    g = len(fc.get("verified", [])) / checked if checked else 1.0
    g -= 0.1 * int(op.get("dropped_uncited") or 0)
    return max(0.5, min(1.0, g))


def combine(scorecard_action: str, ai_action: str | None, scorecard_score: float | None = None,
            confidence: str | None = None, op: dict | None = None) -> dict:
    """Final decision: AI-led weighted blend with a scorecard guardrail.

    ai_score  = AI action and confidence on 0-100 (BUY High 85 ... SELL High 15)
    w_ai      = 0.65 / 0.60 / 0.50 for High / Medium / Low confidence, x reliability of its fact-check
    combined  = w_ai * ai_score + (1 - w_ai) * scorecard score
    action    = BUY if combined >= 60, SELL if <= 40, else HOLD
    guardrail = the AI cannot flip a scorecard BUY into SELL or a scorecard SELL into BUY (-> HOLD)
    """
    if ai_action is None:
        return {"action": scorecard_action, "agreement": "Scorecard only", "score": scorecard_score, "ai_weight": 0.0,
                "note": "Based on the scorecard. Ask the AI analyst to add its reasoning to the decision."}
    conf = (confidence or "Medium").title()
    if conf not in AI_WEIGHT:
        conf = "Medium"
    sc = float(scorecard_score) if scorecard_score is not None else {"BUY": 70.0, "HOLD": 53.0, "SELL": 35.0}[scorecard_action]
    w = round(AI_WEIGHT[conf] * (reliability(op) if op else 1.0), 2)
    ai = AI_SCORE[ai_action][conf]
    combined = round(w * ai + (1 - w) * sc, 1)
    action = "BUY" if combined >= BUY_AT else "SELL" if combined <= SELL_AT else "HOLD"
    basis = f"AI {round(w * 100)}% · scorecard {round((1 - w) * 100)}%"
    note = (f"Combined score {combined:.0f}/100: AI analyst {ai_action} ({conf.lower()} confidence) weighted "
            f"{round(w * 100)}%, scorecard {sc:.0f}/100 weighted {round((1 - w) * 100)}%. "
            f"{BUY_AT:.0f}+ is BUY, {SELL_AT:.0f} or less is SELL.")
    if scorecard_action == "SELL" and action == "BUY" or scorecard_action == "BUY" and action == "SELL":
        return {"action": "HOLD", "agreement": "Guardrail: views opposed", "score": combined, "ai_weight": w,
                "note": note + f" The AI's {action} would overturn the scorecard's {scorecard_action}, which the "
                               "guardrail does not allow from one model alone, so the decision is HOLD."}
    label = "Both agree" if ai_action == scorecard_action else basis
    return {"action": action, "agreement": label, "score": combined, "ai_weight": w, "note": note}
