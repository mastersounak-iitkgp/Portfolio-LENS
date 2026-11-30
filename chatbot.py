"""'Ask anything' assistant grounded in the dashboard's own numbers.

LLM: served by Groq (https://console.groq.com). The key is read from the
GROQ_API_KEY environment variable (put it in .env locally, or in the Space's
secrets on Hugging Face). If the primary model is unavailable or rate-limited
we fall through to the next one; with no key at all the assistant answers a few
questions from simple rules so the tab still works.
"""
from __future__ import annotations

import os
import re
from typing import Iterator

from llm import MODELS, reasoning_effort

SYSTEM_PROMPT = """You are "Lens", a friendly equity research assistant inside an Indian stock-portfolio dashboard.
The user is NOT a finance professional.

GROUNDING RULES (most important — every answer is automatically fact-checked against the data):
- Use ONLY the DASHBOARD DATA below. Never invent prices, ratios, targets, news, dates or events.
- Copy numbers as they appear (rounding is fine). Don't compute new statistics or forecasts.
- If the data doesn't contain the answer, say "the dashboard doesn't have that" and suggest where to check
  (NSE website, the company's annual report). Never fill gaps from general knowledge about the company.
- Every recommendation must give its reason from the data (which number, compared with what).
- Refer to companies by the ticker and the company name EXACTLY as written in the data. Never expand a
  ticker into a name yourself (e.g. don't guess what "RVNL" stands for) — if no name is given, use the ticker.

How to answer:
- Use plain, everyday language. Define any jargon the first time you use it (P/E, ROE, drawdown, YTM...).
- Use ₹ and Indian conventions (lakh, crore, NSE, SEBI, LTCG/STCG). Copy every rupee amount with exactly the unit
  the data gives: an amount written as ₹145.50 is 145.50 rupees, never "₹145 crore" or "₹145 lakh". Only say lakh or
  crore when the data itself says lakh or crore.
- When comparing options, always talk about the trade-off between risk (how much the price swings) and return.
- For "is there something better / safer?" questions, use the holding's "Comparison" lines. They were computed
  by the dashboard and sort peer stocks and tax-free bonds into three groups: "Lower risk, higher return",
  "Lower risk, similar return" and "Slightly more risk, better return", each with its reasons. Quote those reasons,
  mention peer stocks first, and say when a group has nothing.
- For "what should I do with my portfolio / which strategy" questions, use the STRATEGIES section and the
  recommended strategy for the user's risk profile. Stress the 6-month out-of-sample test, not past-year returns.
- Past returns don't predict the future; say so briefly when you rank by return.
- How the dashboard decides: a rule-based scorecard (valuation, business health, trend, risk, plus FinBERT
  sentiment over ALL data = 40% weight) gives one call; an AI analyst reading the same evidence gives a second
  opinion; the FINAL DECISION is BUY/SELL only when both agree, otherwise HOLD. Explain decisions this way.
- When asked what to do, give a clear answer and explain the reasoning from the data, including how the
  stock compares with its peers (FULL PEER ANALYSIS sections) when that data is present.
- Keep it short: 3-6 sentences or a compact bulleted list. Use **bold** for the key takeaway."""


PEER_FACTS_BUDGET_CHARS = 6000


def is_configured() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def active_model() -> str:
    return MODELS[0]


def stream_answer(question: str, history: list[dict], context: dict) -> Iterator[str]:
    """Yield answer text chunks. `history` is a list of {role, content} turns."""
    if not is_configured():
        yield ("⚠️ The AI assistant isn't set up: add `GROQ_API_KEY` to the `.env` file and restart.\n\n"
               + fallback_answer(question, context))
        return
    try:
        import groq
    except ImportError:
        yield "⚠️ Install the Groq SDK first: `pip install groq`.\n\n" + fallback_answer(question, context)
        return

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + "\n\n# DASHBOARD DATA\n" + render_context(context, question)},
        *history[-6:],  # last few turns; the data block carries the rest
        {"role": "user", "content": question},
    ]
    client = groq.Groq(timeout=60, max_retries=2)
    last_error = None
    for model in MODELS:
        produced = False
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
                temperature=0.3,
                max_completion_tokens=2048,
                reasoning_effort=reasoning_effort(),
            )
            finish = None
            for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.delta and choice.delta.content:
                    produced = True
                    yield choice.delta.content
                if choice.finish_reason:
                    finish = choice.finish_reason
            if finish == "length":
                yield "\n\n_(answer cut short)_"
            return
        except groq.AuthenticationError:
            yield "⚠️ Groq rejected the API key. Check `GROQ_API_KEY` in `.env`.\n\n" + fallback_answer(question, context)
            return
        except groq.APIConnectionError:
            yield "⚠️ Couldn't reach Groq — check your internet connection.\n\n" + fallback_answer(question, context)
            return
        except groq.APIStatusError as exc:  # rate limit (429), request too large (413), model gone, 5xx …
            last_error = exc
            if produced:  # don't splice two models' answers together
                yield "\n\n_(the answer was interrupted — please ask again)_"
                return
            continue  # try the next model
    status = getattr(last_error, "status_code", "")
    hint = (" Your Groq plan limits how much can be sent per minute — wait a minute or pick a single stock in "
            "'Focus on'.") if status in (413, 429) else ""
    yield (f"⚠️ The AI service couldn't answer right now ({status}).{hint}\n\n" + fallback_answer(question, context))


def _f(x, fmt="{:.1f}", suffix=""):
    return "n/a" if x is None else fmt.format(x) + suffix


def _mentioned(h: dict, question: str) -> bool:
    q = question.lower()
    words = set(re.findall(r"[a-z0-9&]+", q))
    if h["symbol"].lower() in words:
        return True
    first = (h.get("name") or "").lower().split()
    return bool(first) and len(first[0]) > 3 and first[0] in words


def _brief(h: dict) -> list[str]:
    """One compact block per holding (used when the question isn't about this stock)."""
    fd = h.get("final_decision") or {}
    s = h.get("sentiment") or {}
    lines = [f"### {h['symbol']} — {h['name']} ({h.get('sector_group')})",
             f"- P&L {h['pnl_pct']:+.2f}% ({h['weight_pct']}% of portfolio); past-year return "
             f"{_f(h.get('return_1y_pct'), '{:+.1f}', '%')}, risk {_f(h.get('risk_pct'), suffix='%')}; "
             f"scorecard {h['signal']} ({h['signal_score']}/100); sentiment {s.get('overall')}; "
             f"final decision {fd.get('action')} ({fd.get('agreement')})"]
    seen = set()
    for line in h.get("comparison", []):
        title = line.split(" — ")[0].split(":")[0]
        if title in seen or line.startswith(h["symbol"]):
            continue
        seen.add(title)
        lines.append(f"  - {line[:230]}")
    return lines


def render_context(ctx: dict, question: str = "") -> str:
    """Flatten the dashboard data into a compact Markdown fact sheet.
    LLMs read this far more reliably than deeply nested JSON. To stay within
    the LLM's request-size limit, full detail is given only for the stock(s)
    the question is about (or the chosen focus); the rest get a brief block."""
    p = ctx.get("portfolio", {})
    holdings = ctx.get("holdings", [])
    detailed = {h["symbol"] for h in holdings if h["symbol"] == ctx.get("focus") or _mentioned(h, question)}
    if len(detailed) > 2:
        detailed = set(list(detailed)[:2])
    out = [
        f"Data source: {ctx.get('data_source')}. User's income-tax slab: {ctx.get('user_tax_slab_pct')}%.",
        f"Notes: {ctx.get('notes', '')}",
        "",
        "## Portfolio total",
        f"Invested ₹{p.get('invested', 0):,.2f} · Value now ₹{p.get('current_value', 0):,.2f} · "
        f"P&L ₹{p.get('pnl', 0):+,.2f} ({p.get('pnl_pct', 0):+.2f}%) · Today ₹{p.get('today_change', 0):+,.2f} "
        "(all portfolio amounts are in plain rupees, not lakh or crore)",
        "",
        "## Holdings" + ("" if len(detailed) == len(holdings) else
                         " (full detail only for stocks the question is about; ask about a stock by name for more)"),
    ]
    for h in holdings:
        if h["symbol"] not in detailed:
            out += _brief(h)
            continue
        out += [
            f"### {h['symbol']} — {h['name']} ({h.get('sector_group')})",
            f"- Position: {h['qty']} shares, avg buy ₹{h['avg_price']:.2f}, price now ₹{h['last_price']:.2f}, "
            f"P&L {h['pnl_pct']:+.2f}%, {h['weight_pct']}% of portfolio",
            f"- Last 12 months: return {_f(h.get('return_1y_pct'), '{:+.1f}', '%')}, "
            f"risk (volatility) {_f(h.get('risk_pct'), suffix='%')}, worst fall {_f(h.get('max_drawdown_pct'), suffix='%')}",
            f"- Fundamentals: P/E {_f(h.get('pe'))}, P/B {_f(h.get('pb'), '{:.2f}')}, ROE {_f(h.get('roe_pct'), suffix='%')}, "
            f"debt/equity {_f(h.get('debt_to_equity'), '{:.2f}')}, profit margin {_f(h.get('profit_margin_pct'), suffix='%')}, "
            f"sales growth {_f(h.get('revenue_growth_pct'), '{:+.1f}', '%')}",
            f"- Scorecard signal: {h['signal']} (score {h['signal_score']}/100). {h['signal_summary']}",
        ]
        for pillar, reasons in h.get("signal_reasons", {}).items():
            if reasons:
                out.append(f"  - {pillar}: " + " ".join(reasons))
        s = h.get("sentiment") or {}
        out.append(f"- All-data sentiment (FinBERT over news, filings, results, price, analysts): {s.get('overall')}")
        for src, val in (s.get("by_source") or {}).items():
            out.append(f"  - {src}: {val}")
        ai = h.get("ai_analyst")
        if ai:
            out.append(f"- AI analyst second opinion: {ai['action']} ({ai['confidence']} confidence). {ai['summary']}")
        fd = h.get("final_decision") or {}
        if fd:
            out.append(f"- FINAL DECISION shown in the dashboard: {fd['action']} — {fd['agreement']}. {fd['note']}")
        for t in h.get("key_evidence", []):
            out.append(f"  - evidence: {t}")
        out.append("- Comparison with peers and tax-free bonds (computed by the dashboard):")
        for line in h.get("comparison", []):
            out.append(f"  - {line}")
        out.append("")
    peers = ctx.get("peer_analyses") or {}
    if peers:
        q = question.upper()
        # Only the peer analysis the question is about (or the focus stock), trimmed to a budget:
        # one full analysis alone can exceed Groq's per-request limit on the free tier.
        chosen = [k for k in peers if re.search(rf"{re.escape(k)}", q) or k == ctx.get("focus")]
        for k in chosen[:2]:
            out += ["", f"## FULL PEER ANALYSIS of {k} (Peer analysis tab; computed from live data)"]
            budget = PEER_FACTS_BUDGET_CHARS // max(1, len(chosen[:2]))
            for line in peers[k]:
                if budget - len(line) < 0:
                    out.append("- (further peer facts omitted for length)")
                    break
                out.append(f"- {line}")
                budget -= len(line)
        others = [k for k in peers if k not in chosen]
        if others:
            out.append(f"(Peer analyses also available for: {', '.join(others)} — ask about them by symbol.)")
        out.append("")
    out.append("## Tax-free bonds (yields calculated from live NSE prices)")
    for b in ctx.get("tax_free_bonds", []):
        out.append(f"- {b['label']}: tax-free yield {b['indicative_ytm_pct']}%, equal to a taxable "
                   f"{b['tax_equivalent_yield_pct']}% at the user's slab, {b['years_left']} years left, {b['rating']}")
    if ctx.get("strategies"):
        out += ["", f"## STRATEGIES for the whole portfolio (user's risk profile: {ctx.get('risk_profile')})"]
        out += [f"- {s}" for s in ctx["strategies"]]
        out.append(f"- RECOMMENDED: {ctx.get('recommended_strategy')}")
    return "\n".join(out)


def fallback_answer(question: str, context: dict) -> str:
    """Tiny rule-based answers for when the AI service isn't available."""
    q = question.lower()
    stocks = context.get("holdings", [])
    if not stocks:
        return "No portfolio data loaded yet."
    if any(w in q for w in ("risk", "volatile", "dangerous")):
        s = max(stocks, key=lambda x: x.get("risk_pct") or 0)
        return f"Your riskiest holding is **{s['symbol']}** — its price swings about ±{s.get('risk_pct', 0):.0f}% a year."
    if any(w in q for w in ("worst", "losing", "loss")):
        s = min(stocks, key=lambda x: x.get("pnl_pct") or 0)
        return f"Your weakest position is **{s['symbol']}** at {s['pnl_pct']:+.1f}% since you bought it."
    if any(w in q for w in ("best", "winning", "profit")):
        s = max(stocks, key=lambda x: x.get("pnl_pct") or 0)
        return f"Your best position is **{s['symbol']}** at {s['pnl_pct']:+.1f}% since you bought it."
    if "sell" in q or "buy" in q or "hold" in q:
        lines = [f"- **{s['symbol']}**: {s.get('signal', '?')} (score {s.get('signal_score', '?')})" for s in stocks]
        return "Dashboard signals:\n" + "\n".join(lines)
    if "bond" in q:
        b = context.get("tax_free_bonds", [])
        if b:
            top = b[0]
            return (f"The highest verified tax-free bond yield (from live NSE prices) is **{top['label']}** at {top['indicative_ytm_pct']}% "
                    f"tax-free — like earning {top['tax_equivalent_yield_pct']}% in a fully taxed product at your slab.")
    p = context.get("portfolio", {})
    return (f"Your portfolio is worth ₹{p.get('current_value', 0):,.2f} against ₹{p.get('invested', 0):,.2f} invested "
            f"({p.get('pnl_pct', 0):+.1f}%). Ask about risk, best/worst stocks, buy/sell signals or bonds.")
