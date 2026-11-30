"""LLM peer analyst: reads the COMPUTED peer facts and writes the conclusion.

The model only sees numbered fact lines produced by peer_analysis.fact_lines.
Each point must cite fact numbers (F1, F2 …); uncited points are dropped, and
every number in the output is checked by grounding.verify against the facts.
"""
from __future__ import annotations

import llm

from . import grounding

SYSTEM = """You are a senior Indian equity analyst doing a peer comparison.
You receive numbered FACTS computed from market data. Use ONLY these facts — never outside knowledge
for numbers. Every point must cite the fact numbers it uses, like [F3, F7]. Write plainly for a non-expert.
Return JSON:
{
  "verdict": "one of: best-in-class | above peers | in line with peers | below peers | worst-in-class",
  "summary": "3-4 sentences: where the target stands vs peers on return, risk, valuation, quality",
  "strengths": [{"text": "...", "cites": ["F1"]}],
  "weaknesses": [{"text": "...", "cites": ["F2"]}],
  "top_alternatives": [{"symbol": "...", "category": "grid category name", "reason": "...", "cites": ["F5"]}],
  "watch": "one sentence on what would change the picture"
}
Give 2-4 strengths, 2-4 weaknesses and up to 4 alternatives (prefer 'Lower risk, higher return',
'Similar risk, higher return', 'Lower risk, similar return'; say if none exist)."""


def analyse(target: str, facts: list[str]) -> dict:
    numbered = [f"F{i}. {line}" for i, line in enumerate(facts, 1)]
    src = "\n".join(numbered)
    data, model = llm.complete_json(SYSTEM, f"Target: {target}\n\nFACTS:\n{src}", max_tokens=3000)
    valid = {f"F{i}" for i in range(1, len(facts) + 1)}
    fact_map = {f"F{i}": line for i, line in enumerate(facts, 1)}
    dropped = fixed = 0

    def keep(items, text_key):
        nonlocal dropped, fixed
        out = []
        for it in items or []:
            if not isinstance(it, dict):
                dropped += 1
                continue
            cites = [c.strip().strip("[]") for c in it.get("cites") or []]
            cites = [c for c in cites if c in valid]
            if not cites or not it.get(text_key):
                dropped += 1
                continue
            # numbers must be in the facts this point cites (corrected or dropped otherwise)
            cites, corrected = grounding.recite(str(it[text_key]), cites, fact_map, src)
            if cites is None:
                dropped += 1
                continue
            fixed += corrected
            out.append(it | {"cites": cites})
        return out

    res = {
        "verdict": data.get("verdict"), "summary": data.get("summary") or "", "watch": data.get("watch") or "",
        "strengths": keep(data.get("strengths"), "text"), "weaknesses": keep(data.get("weaknesses"), "text"),
        "top_alternatives": keep(data.get("top_alternatives"), "reason"),
        "dropped": dropped, "citations_corrected": fixed, "model": model, "facts": numbered,
    }
    all_text = " ".join([res["summary"], res["watch"]]
                        + [x["text"] for x in res["strengths"] + res["weaknesses"]]
                        + [x["reason"] for x in res["top_alternatives"]])
    res["check"] = grounding.verify(all_text, src)
    return res
