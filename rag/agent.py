"""Lens: a finance-specialist RAG agent for Indian equities (NSE and BSE).

Pipeline for every question
  1. Scope:    find the stocks the question is about (held stocks by name/symbol, any other NSE/BSE
               listing by symbol), and whether it is about the portfolio, one stock or the market.
  2. Retrieve: hybrid search (BM25 + finance embeddings, metadata-filtered by those stocks) over the
               indexed news, NSE/BSE filings, results, analyst notes, retail posts and reference notes.
               Each passage carries the sentiment of the finance-specialist model for its text type.
  3. Reason:   gpt-oss on Groq reads a portfolio header + the passages and may call deterministic
               finance tools (stock snapshot, live news, results, comparison, indices, what-if…).
  4. Answer:   cites passages as [S1]…; every number is later fact-checked against all the data
               the agent saw (analysis.grounding).
"""
from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator

from data import exchanges
from llm import MODELS

from . import guard, ingest, tools
from .store import store

log = logging.getLogger(__name__)

MAX_ROUNDS = 3
# gpt-oss-120b first, then gpt-oss-20b, then Qwen: each has its own per-minute and per-day token quota on Groq.
AGENT_MODELS = list(dict.fromkeys(MODELS + [m for m in ["qwen/qwen3.8-27b"] if m]))
BUDGET_CHARS = 13000  # ~3.7k tokens of messages per request (Groq free tier: 8k tokens/minute per model)

SYSTEM = """You are Lens, a finance-specialist research analyst for the INDIAN equity market (NSE and BSE), working inside
the user's portfolio dashboard. The user is a retail investor, not a finance professional.

You answer three kinds of question:
A. About the user's holdings or whole portfolio  -> use PORTFOLIO + get_stock / get_portfolio / portfolio_scenario.
B. About any other NSE- or BSE-listed stock      -> get_stock (works for any listing), search_documents, get_live_news.
C. About the market, a sector, a concept or tax  -> market_overview, get_live_news, search_documents (knowledge notes);
   then add one line on what it means for the user's holdings when relevant.

GROUNDING (every answer is automatically fact-checked):
- Use ONLY numbers from PORTFOLIO, PASSAGES or tool results in this conversation. Never use remembered prices, ratios,
  results, targets, dates or events. If the data does not contain it, call a tool; if still missing, say so plainly.
- Cite passages as [S1], [S2] right after the claim they support. When asked about news, filings or results, quote
  what the most relevant passages actually say (headline or filing subject) with their [S#] and date, not only scores.
- Only the stocks listed under PORTFOLIO are owned by the user. For any other stock, talk about buying or avoiding it,
  never about "reducing" or "selling your position".
- The AI analyst's opinion exists only if a tool result shows it; if it says "not run yet", do not claim what it says.
- Copy rupee amounts with the unit given (₹145.50 is 145.50 rupees, never "₹145 crore"). Results tables are in ₹ crore.
- Never convert units yourself (no "trn", "bn", "mn"; keep crore / lakh crore exactly as the data writes them).
- Do the arithmetic only for simple differences or shares of a total; use portfolio_scenario for what-ifs. Never invent
  example prices or amounts: illustrate with the user's real numbers (average price, current price, quantity).
- Read comparisons carefully: a lower P/E or P/B is cheaper; a higher volatility or deeper drawdown is riskier.
- STOCK SNAPSHOTS already given below are complete: do not call get_stock again for those stocks.

FINANCE JUDGEMENT:
- Sentiment comes from three finance-specialist models: ProsusAI/finbert for news and price statements, finbert-tone for
  filings, results and analyst text, FinTwitBERT for retail posts. Treat retail posts as the weakest evidence.
- FinBERT reads tone, not numbers: cross-check a sentiment label against the actual results/prices before relying on it
  (e.g. "loss narrowed" can be scored negative). Point out divergences between price, fundamentals and sentiment.
- Explain decisions with the dual-key rule: BUY/SELL only when scorecard and AI analyst agree, otherwise HOLD.
- Always weigh risk (volatility, drawdown) against return; past returns do not predict future returns.
- India specifics: ₹, lakh/crore, NSE symbols and BSE scrip codes, SEBI rules, STCG/LTCG, T+1 settlement.
- Never promise returns. For a buy/sell question give a clear view with the reasons, then the main risk.

STYLE: plain English, define jargon once, 4-8 sentences or a short bulleted list, **bold** the key takeaway.

""" + guard.UNTRUSTED_RULE


# ------------------------------------------------------------------ scope detection
_WORD = re.compile(r"\b[A-Za-z][A-Za-z0-9&\-]{1,19}\b")
_CODE = re.compile(r"\b(5\d{5})\b")
_COMMON = {"I", "A", "IS", "IT", "OR", "AND", "THE", "MY", "ME", "BUY", "SELL", "HOLD", "NSE", "BSE", "SEBI", "RBI",
           "IPO", "PE", "PB", "ROE", "EPS", "GST", "TAX", "LTCG", "STCG", "AI", "ETF", "SIP", "FD", "NAV", "CEO",
           "FII", "DII", "GDP", "Q1", "Q2", "Q3", "Q4", "FY", "YOY", "QOQ", "NIFTY", "SENSEX", "VIX", "US", "UK", "INR",
           "WHAT", "WHY", "HOW", "SHOULD", "CAN", "DO", "DOES", "ARE", "WILL", "ON", "IN", "OF", "TO", "FOR", "BE",
           "ALL", "ANY", "NEW", "BEST", "GOOD", "BAD", "NOW", "TODAY", "RISK", "SAFE", "BANK", "POWER", "INDIA"}
PORTFOLIO_WORDS = ("my ", "portfolio", "holding", "i own", "i hold", "my stocks", "position", "invested")


_CAPRUN = re.compile(r"\b([A-Z][A-Za-z0-9&.\-]+(?:\s+[A-Z][A-Za-z0-9&.\-]+){0,3})")
_SENTENCE_START = {"What", "Why", "How", "Should", "Can", "Is", "Are", "Do", "Does", "Tell", "Compare", "Give", "Show",
                   "Which", "When", "Will", "Would", "Explain", "Please", "Hi", "Hello", "And", "But", "Also", "I", "My"}


def _name_key(name: str) -> str:
    return exchanges._norm_name(name)


def scope(question: str, ctx: dict) -> dict:
    held = {h["symbol"]: h for h in ctx.get("holdings", [])}
    q = question
    ql = " " + re.sub(r"[^a-z0-9& ]", " ", q.lower()) + " "
    words = set(ql.split())
    mentioned = []
    for s_, h in held.items():
        key = _name_key(h.get("name") or "")
        two = " ".join(key.split()[:2])
        if s_.lower() in words or (len(two.split()) == 2 and f" {two} " in " " + _name_key(q) + " "):
            mentioned.append(s_)
    others = []
    for tok in set(_WORD.findall(q)) | set(_CODE.findall(q)):  # explicit tickers / BSE codes
        t = tok.upper()
        if t in _COMMON or t in held or (len(t) < 3 and not t.isdigit()):
            continue
        if not (tok.isupper() or tok.isdigit()):
            continue
        rec = exchanges.listing(t)
        if rec:
            others.append(rec["symbol"])
    for run_ in _CAPRUN.findall(q):  # company names, e.g. "Reliance Industries", "Tata Motors"
        parts = [w for w in run_.split() if w not in _SENTENCE_START]
        if len(parts) < 2:
            continue
        phrase = " ".join(parts)
        key = _name_key(phrase)
        hits = [h for h in exchanges.resolve(phrase, 3) if (h.get("name") and _name_key(h["name"]).startswith(key))]
        if hits and hits[0]["symbol"] not in mentioned:
            sym = hits[0]["symbol"]
            (mentioned if sym in held else others).append(sym)
    if ctx.get("focus") and ctx["focus"] in held and ctx["focus"] not in mentioned:
        mentioned.append(ctx["focus"])
    others = [o for o in dict.fromkeys(others) if o not in mentioned]
    portfolio = any(w in q.lower() for w in PORTFOLIO_WORDS) or bool(mentioned)
    kind = "portfolio" if (portfolio and not others) else ("stock" if (mentioned or others) else "market")
    return {"held": mentioned[:3], "others": others[:3], "kind": kind}


# ------------------------------------------------------------------ context
def header(ctx: dict) -> str:
    p = ctx.get("portfolio", {})
    lines = [f"PORTFOLIO ({ctx.get('data_source')}; amounts in plain rupees; tax slab {ctx.get('user_tax_slab_pct')}%; "
             f"risk profile {ctx.get('risk_profile')})",
             f"Invested ₹{p.get('invested', 0):,.2f} | value ₹{p.get('current_value', 0):,.2f} | P&L ₹{p.get('pnl', 0):+,.2f} "
             f"({p.get('pnl_pct', 0):+.2f}%) since purchase | change today ₹{p.get('today_change', 0):+,.2f}"]
    for h in ctx.get("holdings", []):
        fd = (h.get("final_decision") or {}).get("action")
        lines.append(f"- {h['symbol']} ({h['name']}; sector: {h.get('sector_group')}): {h['qty']} sh @ ₹{h['avg_price']:.2f}, "
                     f"now ₹{h['last_price']:.2f}, P&L since purchase {h['pnl_pct']:+.2f}%, weight {h['weight_pct']}%, "
                     f"scorecard {h['signal']} {h['signal_score']}, sentiment {(h.get('sentiment') or {}).get('overall')}, "
                     f"final {fd}")
    return "\n".join(lines)


class Sources:
    """Numbers passages [S1]… across the whole answer and keeps their metadata for the UI."""

    def __init__(self):
        self.items: list[dict] = []
        self.by_id: dict[str, str] = {}
        self.seen: dict[str, str] = {}  # S# -> the passage text the model was shown (for citation checks)
        self.flagged = 0                # passages that contained instruction-like text

    def add(self, d: dict) -> str:
        key = d.get("id") or d.get("link") or d.get("text")
        if key in self.by_id:
            return self.by_id[key]
        sid = f"S{len(self.items) + 1}"
        self.by_id[key] = sid
        sent = d.get("sentiment") or {}
        self.items.append({"id": sid, "text": d.get("text", "")[:300], "title": d.get("title"), "symbol": d.get("symbol"),
                           "type": d.get("doc_type"), "source": d.get("source"), "exchange": d.get("exchange"),
                           "date": (d.get("date") or d.get("period") or "")[:10] or None, "link": d.get("link"),
                           "sentiment": sent.get("label"), "score": sent.get("score"), "model": sent.get("model")})
        return sid

    def render(self, docs: list[dict]) -> str:
        """Passages as text for the model. Their text comes from outside sources, so it is sanitised."""
        out = []
        for d in docs:
            text, flagged = guard.sanitize(d.get("text"))
            title, flagged_t = guard.sanitize(d.get("title")) if d.get("title") else (None, False)
            source = guard.sanitize(d.get("source"))[0] if d.get("source") else None
            self.flagged += int(flagged or flagged_t)
            d = {**d, "text": text, "title": title, "source": source}
            sid = self.add(d)
            sent = d.get("sentiment") or {}
            meta = " · ".join(x for x in [d.get("symbol") or "market", d.get("doc_type"), d.get("exchange"),
                                          d.get("source"), (d.get("date") or d.get("period") or "")[:10],
                                          (f"{sent.get('label')} {sent.get('score'):+.2f} by {str(sent.get('model')).split('/')[-1]}"
                                           if sent.get("score") is not None else None)] if x)
            title = f"{d['title']}: " if d.get("title") and d.get("doc_type") in ("knowledge", "profile") else ""
            self.seen[sid] = f"{d.get('title') or ''} {title}{d['text'][:320]}"
            out.append(f"[{sid}] ({meta}) {title}{d['text'][:320]}")
        return "\n".join(out)


def _ensure_indexed(ctx: dict, symbols: list[str]):
    """Make sure held stocks' documents are in the index (cheap: their analysis is already in memory)."""
    from server import core
    try:
        P = core.portfolio(ctx["source"])
    except Exception:
        return
    for s in symbols:
        a = P["analyses"].get(s)
        if a and store().count(symbol=s) < 3:
            try:
                ingest.ingest_analysis(a)
            except Exception as exc:
                log.info("ingest %s failed: %s", s, exc)


def warm(ctx_symbols: list[str] | None = None):
    """Called at server start: load the knowledge notes and the BSE filings feed."""
    try:
        if store().count(doc_type="knowledge") < len(ingest.knowledge.KNOWLEDGE):
            ingest.ingest_knowledge()
        ingest.ingest_bse_feed()
    except Exception as exc:
        log.warning("RAG warm-up failed: %s", exc)


# ------------------------------------------------------------------ the loop
def _size(msgs: list[dict]) -> int:
    return sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or "")) for m in msgs)


def _shrink(msgs: list[dict]):
    """Keep the request under the per-minute token budget: shorten the oldest tool results first."""
    for m in msgs:
        if _size(msgs) <= BUDGET_CHARS:
            return
        if m["role"] == "tool" and len(m["content"]) > 700:
            closing = "\n</untrusted_data>" if m["content"].startswith("<untrusted_data") else ""
            m["content"] = m["content"][:700] + "…(shortened)" + closing


def _retry_after(exc) -> float | None:
    """Seconds Groq asks us to wait (header, or 'try again in 1m2.5s' in the message)."""
    try:
        v = exc.response.headers.get("retry-after")
        if v:
            return float(v)
    except Exception:
        pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(exc))
    return (int(m.group(1) or 0) * 60 + float(m.group(2))) if m else None


class RateLimited(RuntimeError):
    def __init__(self, wait: float | None, exc):
        super().__init__(str(exc))
        self.wait, self.status_code = wait, 429


def _call(client, msgs, use_tools: bool, prefer: int):
    import groq
    order = AGENT_MODELS[prefer:] + AGENT_MODELS[:prefer]
    last, waits = None, []
    for model in order:
        for attempt in range(2):
            try:
                kw = dict(model=model, messages=msgs, temperature=0.2, max_completion_tokens=1400)
                if "gpt-oss" in model:
                    kw["reasoning_effort"] = "medium"
                else:
                    kw["reasoning_format"] = "hidden"  # keep the model's <think> text out of the answer
                if use_tools:
                    kw.update(tools=tools.SCHEMAS, tool_choice="auto", parallel_tool_calls=True)
                return client.chat.completions.create(**kw), model
            except groq.RateLimitError as exc:
                last = exc
                waits.append(_retry_after(exc))
                break  # the other model has its own per-minute budget
            except groq.BadRequestError as exc:  # e.g. a malformed tool call: retry once, then next model
                last = exc
                if "tool" in str(exc).lower() and attempt == 0:
                    continue
                break
            except groq.APIStatusError as exc:
                last = exc
                break
    if isinstance(last, groq.RateLimitError):
        known = [w for w in waits if w is not None]
        raise RateLimited(min(known) if known else None, last)
    raise last or RuntimeError("no model answered")


def run(question: str, history: list[dict], ctx: dict) -> Iterator[tuple[str, object]]:
    """Yields ("step", text), ("answer", chunk), and finally ("done", {sources, evidence_text, model})."""
    import groq

    sc = scope(question, ctx)
    src = Sources()
    evidence_text = [header(ctx)]
    policy = guard.screen_question(question, bool(sc["held"] or sc["others"]), bool(history))
    if policy:  # declined or out of scope: answered by code, the model is not called
        yield "answer", policy
        yield "done", {"sources": [], "evidence_text": "", "model": None, "guard": {"policy": True}}
        return
    yield "step", {"portfolio": "Reading your portfolio", "stock": "Identifying the stocks you asked about",
                   "market": "Scoping a market-wide question"}[sc["kind"]]
    _ensure_indexed(ctx, sc["held"] or ([h["symbol"] for h in ctx.get("holdings", [])] if sc["kind"] == "portfolio" else []))
    pre = ""
    snap_syms = (sc["others"] + sc["held"])[:3]
    if snap_syms:
        yield "step", f"Analysing {', '.join(snap_syms)} (NSE/BSE data)"
        with ThreadPoolExecutor(max_workers=3) as pool:
            snaps = list(pool.map(lambda s: tools.run("get_stock", {"symbol": s}, ctx), snap_syms))
        pre = "\n".join(guard.sanitize(s)[0] for s in snaps)
        evidence_text += snaps
    targets = sc["held"] + sc["others"]
    yield "step", "Retrieving evidence (BM25 + finance embeddings)" + (f" for {', '.join(targets)}" if targets else "")
    hits = store().search(question, symbols=targets or None, k=8 if targets else 7,
                          include_general=True, max_per_type=3)
    passages = src.render(hits)
    evidence_text.append(passages)

    # Trusted context (the rules and the user's own portfolio) is the system prompt. Everything fetched from
    # outside sources goes in a delimited data block in the user turn, so it cannot pose as instructions.
    data = ((f"STOCK SNAPSHOTS (tool get_stock)\n{pre}\n\n") if pre else "") \
        + "PASSAGES (retrieved for this question; cite as [S#])\n" + (passages or "(none matched — use tools)")
    msgs = [{"role": "system", "content": SYSTEM + "\n\n" + header(ctx)}]
    for m in history[-4:]:
        msgs.append({"role": m["role"], "content": m["content"][:1200]})
    msgs.append({"role": "user", "content": guard.wrap("retrieval", data) + "\n\nQUESTION: " + question})

    client = groq.Groq(timeout=90, max_retries=1)
    model_used = None
    answer = None
    for rnd in range(MAX_ROUNDS + 1):
        _shrink(msgs)
        final_round = rnd == MAX_ROUNDS
        try:
            try:
                resp, model_used = _call(client, msgs, use_tools=not final_round, prefer=0)
            except RateLimited as rl:
                if rl.wait is None or rl.wait > 45:
                    raise
                yield "step", f"Waiting {rl.wait:.0f} s for the AI provider's per-minute limit"
                time.sleep(rl.wait + 1)
                resp, model_used = _call(client, msgs, use_tools=not final_round, prefer=0)
        except Exception as exc:
            status = getattr(exc, "status_code", "")
            daily = "per day" in str(exc)
            wait = getattr(exc, "wait", None)
            if status in (413, 429) and daily:
                why = ("The free daily AI quota on Groq is used up for now"
                       + (f"; it frees up gradually, so try again in about {max(1, round(wait / 60))} minutes." if wait else "."))
            elif status in (413, 429):
                why = "Groq's free tier allows 8,000 tokens a minute per model; wait a minute and ask again."
            else:
                why = f"The AI service couldn't answer right now ({status or type(exc).__name__})."
            body = why
            if src.items:  # still useful: show the evidence that was retrieved, without AI interpretation
                body += "\n\n**Evidence retrieved for your question** (no AI interpretation):\n" + "\n".join(
                    f"- [{x['id']}] {x['text'][:200]}" + (f" ({x['source']}, {x['date']})" if x.get("date") else "")
                    for x in src.items[:6])
            yield "answer", body
            yield "done", {"sources": src.items, "evidence_text": "\n".join(evidence_text), "model": model_used,
                           "error": True}
            return
        msg = resp.choices[0].message
        calls = msg.tool_calls or []
        if not calls:
            answer = msg.content or "I couldn't produce an answer from the data."
            break
        msgs.append({"role": "assistant", "content": msg.content or "",
                     "tool_calls": [{"id": c.id, "type": "function",
                                     "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                    for c in calls]})
        parsed = []
        for c in calls:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            parsed.append((c, args))
            yield "step", tools.label(c.function.name, args)

        def exec_one(item):
            c, args = item
            name = c.function.name
            if name == "search_documents":  # number passages for citation
                res = tools.search_documents(args.get("query", question), args.get("symbols"),
                                             args.get("doc_types"), args.get("days"))
                return src.render(res["passages"]) or "No matching passages."
            out = tools.run(name, args, ctx)
            if name == "get_live_news":
                try:
                    data = json.loads(out.split("…(truncated)")[0])
                    docs = [{"text": h["title"], "doc_type": "news" if args.get("symbol") else "macro",
                             "source": h["outlet"], "date": h["date"], "link": h["link"], "symbol": args.get("symbol"),
                             "sentiment": {"label": h["sentiment"], "score": h["score"], "model": "ProsusAI/finbert"}}
                            for h in data.get("headlines", [])]
                    if docs:
                        return (f"Average news sentiment {data.get('average_sentiment')} "
                                f"({data.get('counts')}) by ProsusAI/finbert:\n" + src.render(docs))
                except Exception:
                    pass
            return guard.sanitize(out)[0]  # tool JSON can carry outside text (company names, headlines)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(exec_one, parsed))
        for (c, _), res in zip(parsed, results):
            msgs.append({"role": "tool", "tool_call_id": c.id, "content": guard.wrap(c.function.name, res)})
            evidence_text.append(res)
        time.sleep(0.2)

    # Check the answer in code before the user sees it: numbers, citations, promises of returns.
    answer = answer or "I couldn't produce an answer from the data."
    evidence = "\n".join(evidence_text) + "\n" + question
    yield "step", "Checking the answer against the data"
    rev = guard.review(answer, evidence, src.seen)
    revised = False
    if not rev["ok"]:  # one revision round with the failures spelled out
        yield "step", "Revising statements that didn't match the data"
        msgs.append({"role": "assistant", "content": answer})
        msgs.append({"role": "user", "content": guard.feedback(rev)})
        _shrink(msgs)
        try:
            resp, m2 = _call(client, msgs, use_tools=False, prefer=0)
            fixed = (resp.choices[0].message.content or "").strip()
            if fixed:
                answer, model_used, revised = fixed, m2, True
        except Exception as exc:  # rate limit etc.: the original answer still goes through enforce()
            log.info("answer revision failed: %s", exc)
    answer, report = guard.enforce(answer, evidence, src.seen)
    report |= {"revised": revised, "flagged_passages": src.flagged,
               "first_draft": {k: len(v) for k, v in rev.items() if k != "ok"}}
    for i in range(0, len(answer), 60):
        yield "answer", answer[i:i + 60]
    yield "done", {"sources": src.items, "evidence_text": "\n".join(evidence_text), "model": model_used,
                   "guard": report}
