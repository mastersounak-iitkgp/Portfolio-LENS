"""End-to-end check of the running app against independent recomputation and NSE's own data.

Run the API first (uvicorn server.api:app --port 8000), then:
    python scripts/live_check.py [--base http://127.0.0.1:8000] [--no-llm]

Each check prints PASS / WARN / FAIL with the evidence. Exit code 1 if anything FAILs.
Nothing here trusts the app's own numbers: prices are compared with NSE's bhavcopy, bond inputs
with NSE's debt master, yields are recomputed with an independent solver, results are re-read
from the XBRL filings, and every AI claim is checked against the evidence it cites.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis import grounding  # noqa: E402

NSE_HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/124.0 Safari/537.36", "Referer": "https://www.nseindia.com/"}
TF = re.compile(r"TAX\s*-?\s*FREE|TAXFREE|\bTF\b", re.I)
results = {"PASS": 0, "WARN": 0, "FAIL": 0}


def report(status: str, name: str, detail: str = "") -> None:
    results[status] += 1
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))


def check(cond: bool, name: str, detail: str = "", warn: bool = False) -> bool:
    report("PASS" if cond else ("WARN" if warn else "FAIL"), name, "" if cond else detail)
    return cond


class Api:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def get(self, path: str, timeout: int = 400):
        r = requests.get(self.base + path, timeout=timeout)
        return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text)

    def post(self, path: str, body=None, timeout: int = 400):
        r = requests.post(self.base + path, json=body, timeout=timeout)
        ct = r.headers.get("content-type", "")
        return r.status_code, (r.json() if ct.startswith("application/json") else r.text)


# ------------------------------------------------------------------ independent NSE data
def nse_bhavcopy_latest() -> tuple[date, dict]:
    d = date.today()
    for _ in range(10):
        r = requests.get(f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip",
                         headers=NSE_HDR, timeout=30)
        if r.status_code == 200:
            z = zipfile.ZipFile(io.BytesIO(r.content))
            import csv
            rows = list(csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode())))
            return d, {(x["TckrSymb"], x["SctySrs"]): x for x in rows}
        d -= timedelta(days=1)
    return d, {}


def nse_debt_master() -> dict:
    import csv
    r = requests.get("https://nsearchives.nseindia.com/content/equities/DEBT.csv", headers=NSE_HDR, timeout=30)
    rows = list(csv.reader(io.StringIO(r.content.decode("latin-1"))))
    head = [h.strip() for h in rows[0]]
    return {(x[0].strip(), x[2].strip()): dict(zip(head, [c.strip() for c in x])) for x in rows[1:] if x}


def solve_yield(price: float, flows: list[tuple[date, float]], settle: date) -> float:
    """Independent Newton solver (the app uses bisection)."""
    y = 0.06
    for _ in range(100):
        f = sum(cf / (1 + y) ** ((d - settle).days / 365) for d, cf in flows) - price
        df = sum(-((d - settle).days / 365) * cf / (1 + y) ** ((d - settle).days / 365 + 1) for d, cf in flows)
        y -= f / df
    return y * 100


# ------------------------------------------------------------------ checks
def check_portfolio(api: Api, bhav: dict, bhav_day: date) -> dict:
    print("\n== Portfolio ==")
    code, p = api.get("/api/portfolio")
    if not check(code == 200, "portfolio loads", f"HTTP {code}"):
        return {}
    rows, t = p["rows"], p["totals"]
    check(abs(sum(r["value"] for r in rows) - t["value"]) < 1, "total value = sum of positions")
    check(abs(t["value"] - t["invested"] - t["pnl"]) < 1, "P&L = value − invested")
    check(abs(sum(r["weight"] for r in rows) - 100) < 0.01, "weights sum to 100%")
    for r in rows:
        check(abs(r["qty"] * r["ltp"] - r["value"]) < 0.5 and abs(r["value"] - r["invested"] - r["pnl"]) < 0.5,
              f"{r['symbol']} value/P&L arithmetic")
        b = bhav.get((r["symbol"], "EQ")) or bhav.get((r["symbol"], "BE"))
        if b:
            close = float(b["ClsPric"])
            gap = abs(r["ltp"] - close) / close * 100
            check(gap < 1.0, f"{r['symbol']} price vs NSE official close {bhav_day}",
                  f"app ₹{r['ltp']} vs NSE ₹{close} ({gap:.2f}% apart)", warn=gap < 3)
        else:
            report("WARN", f"{r['symbol']} not in NSE bhavcopy {bhav_day} (EQ/BE series)")
    check_against_kite(rows, t)
    return p


def check_against_kite(rows: list, totals: dict) -> None:
    """Independent check: re-read holdings + open CNC positions straight from Zerodha's API."""
    try:
        import os
        from dotenv import load_dotenv
        from kiteconnect import KiteConnect
        load_dotenv(ROOT / ".env")
        k = KiteConnect(api_key=os.getenv("KITE_API_KEY"))
        k.set_access_token(os.getenv("KITE_ACCESS_TOKEN"))
        raw = {}
        for h in k.holdings():
            q = int(h["quantity"]) + int(h.get("t1_quantity", 0))
            if q > 0:
                raw.setdefault(h["tradingsymbol"], []).append((q, float(h["average_price"]), float(h["last_price"])))
        for x in k.positions()["net"]:
            if x["product"] == "CNC" and int(x["quantity"]) > 0:
                raw.setdefault(x["tradingsymbol"], []).append((int(x["quantity"]), float(x["average_price"]), float(x["last_price"])))
    except Exception as exc:
        report("WARN", "Zerodha cross-check skipped", str(exc)[:160])
        return
    app = {r["symbol"]: r for r in rows}
    check(set(app) == set(raw), "holdings = exactly the stocks in Zerodha", f"app {sorted(app)} vs Kite {sorted(raw)}")
    inv = val = 0.0
    for sym, lots in raw.items():
        q = sum(l[0] for l in lots); cost = sum(l[0] * l[1] for l in lots); last = lots[-1][2]
        inv += cost; val += q * last
        r = app.get(sym)
        if r:
            check(r["qty"] == q and abs(r["avg"] - cost / q) < 0.01 and abs(r["ltp"] - last) < 0.01,
                  f"{sym} qty/avg/LTP match Zerodha", f"app {r['qty']}@{r['avg']} ltp {r['ltp']} vs Kite {q}@{cost/q:.2f} ltp {last}")
    check(abs(totals["invested"] - inv) < 0.01 and abs(totals["value"] - val) < 0.01,
          "portfolio totals match Zerodha", f"app {totals['invested']:.2f}/{totals['value']:.2f} vs Kite {inv:.2f}/{val:.2f}")


def check_stock(api: Api, sym: str, held: bool) -> dict | None:
    code, s = api.get(f"/api/stock/{quote(sym)}")
    if not check(code == 200, f"stock {sym} loads", f"HTTP {code}: {str(s)[:200]}"):
        return None
    v = s["verdict"]
    have = [p for p in v["pillars"] if p["score"] is not None]
    score = sum(p["weight"] * p["score"] for p in have) / sum(p["weight"] for p in have) if have else 50
    check(abs(score - v["score"]) < 0.2, f"{sym} scorecard = weighted mean of pillars", f"{score:.1f} vs {v['score']}")
    want = "BUY" if v["score"] >= 62 else "SELL" if v["score"] < 45 else "HOLD"
    check(v["action"] == want, f"{sym} action matches thresholds", f"{v['action']} at {v['score']}")
    check((s["held"] is not None) == held, f"{sym} held flag")
    # final decision rule
    op = s.get("opinion")
    fin = s["final"]["action"]
    if op:
        a, b = v["action"], op["action"]
        conf = (op.get("confidence") or "Medium").title()
        fc = op.get("fact_check") or {}
        n = len(fc.get("verified", [])) + len(fc.get("unverified", []))
        g = max(0.5, min(1.0, (len(fc.get("verified", [])) / n if n else 1.0) - 0.1 * int(op.get("dropped_uncited") or 0)))
        w = round({"High": 0.65, "Medium": 0.60, "Low": 0.50}.get(conf, 0.60) * g, 2)
        ai = {"BUY": {"High": 85, "Medium": 75, "Low": 65}, "HOLD": {"High": 50, "Medium": 50, "Low": 50},
              "SELL": {"High": 15, "Medium": 25, "Low": 35}}[b].get(conf, 50)
        comb = w * ai + (1 - w) * v["score"]
        exp = "BUY" if comb >= 60 else "SELL" if comb <= 40 else "HOLD"
        if (a, exp) in (("SELL", "BUY"), ("BUY", "SELL")):
            exp = "HOLD"  # guardrail
        check(fin == exp, f"{sym} final decision rule (AI-led blend)", f"scorecard {a} {v['score']} + AI {b} {conf} -> {comb:.1f} {fin}")
    else:
        check(fin == v["action"], f"{sym} final = scorecard while AI pending")
    # official financials re-read independently from the XBRL
    if s["fin_meta"]["quarterly"]["source"] and s["fin_meta"]["quarterly"]["source"].startswith("NSE"):
        q = [r for r in s["quarterly"] if r.get("link")]
        check(all(r["link"].startswith("https://nsearchives.nseindia.com/") for r in q), f"{sym} every quarter links to its NSE filing")
        for c in s["crosscheck"]:
            for k in ("revenue", "profit"):
                d = c[k]["diff_pct"]
                if d is not None:
                    check(d <= 2, f"{sym} {c['period']} {k}: Yahoo vs NSE filing",
                          f"NSE {c[k]['nse']:.0f} cr vs Yahoo {c[k]['yahoo']:.0f} cr ({d:.1f}% apart) — app shows NSE", warn=True)
    else:
        report("WARN", f"{sym} quarterly results not from NSE filing", str(s["fin_meta"]["quarterly"]))
    return s


def check_sentiment(api: Api, sym: str) -> None:
    code, s = api.get(f"/api/sentiment/{sym}")
    if not check(code == 200, f"sentiment {sym} loads"):
        return
    have = [x for x in s["sources"] if x["score"] is not None]
    fused = sum(x["weight"] * x["score"] for x in have) / sum(x["weight"] for x in have) if have else 0
    check(abs(fused - s["score"]) < 0.01, f"{sym} sentiment = weighted mean of sources", f"{fused:.3f} vs {s['score']:.3f}")
    lab = lambda x: "Positive" if x >= 0.15 else "Negative" if x <= -0.15 else "Neutral"  # noqa: E731
    check(s["label"] == lab(s["score"]), f"{sym} sentiment label matches score")
    fin = [i for i in s["items"] if i["source"] == "financials"]
    if fin:
        check(all("NSE" in i["meta"] or "Yahoo" in i["meta"] for i in fin), f"{sym} every results sentence names its source")


def check_ai_opinion(api: Api, sym: str) -> None:
    code, r = api.post(f"/api/ai-opinion/{sym}")
    if code != 200 or not r.get("opinion"):
        report("WARN", f"AI analyst {sym} unavailable", str(r.get("error") if isinstance(r, dict) else r)[:160])
        return
    op = r["opinion"]
    cited = {c.split(":", 1)[0]: c.split(":", 1)[1] for c in op["cited"]}
    pts = op["positives"] + op["negatives"]
    check(all(p["evidence"] and all(e in cited for e in p["evidence"]) for p in pts),
          f"AI analyst {sym}: every point cites existing evidence")
    # per-point: numbers in a point must appear in the evidence IT cites (stricter than the app's global check)
    bad = []
    for p in pts:
        src = "\n".join(cited[e] for e in p["evidence"] if e in cited)
        v = grounding.verify(p["point"], src)
        if v["unverified"]:
            bad.append(f"'{p['point'][:70]}…' {v['unverified']}")
    check(not bad, f"AI analyst {sym}: numbers match the cited evidence", "; ".join(bad), warn=True)
    check(op["check"]["status"] in ("ok", "none"), f"AI analyst {sym}: app fact-check", op["check"]["text"], warn=True)


def check_bonds(api: Api, master: dict) -> None:
    print("\n== Tax-free bonds ==")
    for slab in (0, 30):
        code, b = api.get(f"/api/bonds?slab={slab}")
        if not check(code == 200 and b.get("available"), f"bonds load (slab {slab})", str(b)[:200]):
            return
        rows = [r for r in b["rows"] if r["in_set"]]
        check(len(rows) >= 5, f"at least 5 bonds with a verified yield (slab {slab})", f"{len(rows)}")
        for r in rows:
            exp = r["ytm_pct"] / (1 - slab / 100)
            # both shown values are rounded to 2 dp: YTM rounding (±0.005) is magnified by 1/(1-slab)
            tol = 0.005 / (1 - slab / 100) + 0.005 + 1e-9
            if abs(exp - r["tax_equivalent_yield_pct"]) > tol:
                report("FAIL", f"{r['symbol']} tax-equivalent yield at {slab}%", f"{r['tax_equivalent_yield_pct']} vs {exp:.2f}")
    settle = date.today() + timedelta(days=1)
    for r in rows:
        m = master.get((r["symbol"], r["series"]))
        ok_master = m is not None and abs(float(m["IP RATE"]) - r["coupon_pct"]) < 1e-9 \
            and datetime.strptime(m["REDEMPTION DATE"], "%d-%b-%Y").date().isoformat() == r["maturity"] \
            and abs(float(m["FACE VALUE"]) - r["face_value"]) < 1e-9
        check(ok_master, f"{r['symbol']} coupon/maturity/face value = NSE debt master")
        check(bool(TF.search(r["nse_name"])), f"{r['symbol']} NSE name states tax-free", r["nse_name"])
        mat = date.fromisoformat(r["maturity"])
        nxt = date.fromisoformat(r["next_coupon"])
        c = r["coupon_pct"] / 100 * r["face_value"]
        flows, d = [], nxt
        while d < mat:
            flows.append((d, c))
            prev = d
            try:
                d = d.replace(year=d.year + 1)
            except ValueError:
                d = d.replace(year=d.year + 1, day=28)
        prev = flows[-1][0] if flows else nxt.replace(year=nxt.year - 1)
        flows.append((mat, r["face_value"] + c * (mat - prev).days / 365))
        y = solve_yield(r["price"], flows, settle)
        check(abs(y - r["ytm_pct"]) < 0.02, f"{r['symbol']} yield recomputed independently", f"{y:.3f} vs {r['ytm_pct']}")
        check(4.0 <= r["ytm_pct"] <= 7.5, f"{r['symbol']} yield in a plausible band for AAA tax-free bonds",
              f"{r['ytm_pct']}%", warn=True)
    refused = [r for r in b["rows"] if not r["in_set"]]
    check(all(r["status"] for r in refused), "every bond without a yield states why")


def check_peers(api: Api, sym: str, listed: set[str]) -> None:
    code, d = api.get(f"/api/peers/{quote(sym)}?horizon=1Y")
    if not check(code == 200, f"peers {sym} loads", f"HTTP {code}: {str(d)[:200]}"):
        return
    me = d["me"]
    risk_lo, risk_hi, ret_pts = 0.90, 1.10, 4.0
    bad = []
    for cell in d["grid"]:
        for it in cell["items"]:
            ratio = it["vol"] / me["vol"]
            rc = "lower" if ratio < risk_lo else "higher" if ratio > risk_hi else "similar"
            dr = it["ret"] - me["ret"]
            tc = "higher" if dr > ret_pts else "lower" if dr < -ret_pts else "similar"
            if (rc, tc) != (cell["risk"], cell["ret"]):
                bad.append(f"{it['symbol']} in {cell['title']} but is {rc} risk / {tc} return")
            if f"{it['ret']:+.1f}%" not in it["explain"] and it["kind"] != "Tax-free bond":
                bad.append(f"{it['symbol']} reason text lacks its own return {it['ret']:+.1f}%")
    check(not bad, f"peers {sym}: every alternative sits in the right risk/return cell", "; ".join(bad[:5]))
    stocks = [p["symbol"] for p in d["discovery"]["peers"]]
    unlisted = [s for s in stocks if s not in listed]
    check(not unlisted, f"peers {sym}: every peer stock is NSE-listed", ", ".join(unlisted))
    check(all("【" not in (p["why"] or "") for p in d["discovery"]["peers"]), f"peers {sym}: no raw citation markers")
    # ratios table: the target row and medians are consistent
    for g in d["ratios"]:
        for col in g["columns"]:
            vals = sorted(r["values"][col["col"]] for r in g["rows"] if r["kind"] == "Peer stock" and r["values"][col["col"]] is not None)
            if vals:
                n = len(vals)
                med = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
                if g["median"][col["col"]] is None or abs(med - g["median"][col["col"]]) > 1e-6:
                    report("FAIL", f"peers {sym}: median of {col['label']}", f"{g['median'][col['col']]} vs {med}")
    report("PASS", f"peers {sym}: medians recomputed")
    code, perf = api.get(f"/api/peers/{quote(sym)}/performance?period=1Y&compare={','.join(d['best_peers'][:3])}")
    check(code == 200 and all(abs(s[0]["v"] - 100) < 1e-6 for s in perf["series"].values() if s),
          f"peers {sym}: performance series rebased to 100")


def check_peer_ai(api: Api, sym: str) -> None:
    code, a = api.post(f"/api/peers/{sym}/ai?horizon=1Y")
    if code != 200:
        report("WARN", f"peer AI {sym} unavailable", str(a)[:160])
        return
    facts = {f.split(".", 1)[0]: f.split(".", 1)[1] for f in a["facts"]}
    items = [(x["text"], x["cites"]) for x in a["strengths"] + a["weaknesses"]] + \
            [(x["reason"], x["cites"]) for x in a["top_alternatives"]]
    check(all(c and all(i in facts for i in c) for _, c in items), f"peer AI {sym}: every point cites existing facts")
    bad = []
    for text, cites in items:
        v = grounding.verify(text, "\n".join(facts[i] for i in cites if i in facts))
        if v["unverified"]:
            bad.append(f"'{text[:60]}…' {v['unverified']}")
    check(not bad, f"peer AI {sym}: numbers match the cited facts", "; ".join(bad[:4]), warn=True)
    syms = {x["symbol"] for x in a["top_alternatives"]}
    in_facts = [s for s in syms if any(s in f for f in a["facts"])]
    check(len(in_facts) == len(syms), f"peer AI {sym}: alternatives come from the facts", str(syms - set(in_facts)))


def check_chat(api: Api) -> None:
    print("\n== Ask AI ==")
    qs = [
        ("Which of my stocks is the riskiest?", None),
        ("What is the P/E ratio of TCS?", "dashboard doesn"),           # not in the data -> must say so
        ("What does RVNL stand for?", None),
        ("Is a tax-free bond better than HCC for me?", None),
    ]
    import time
    for n, (q, must) in enumerate(qs):
        if n:
            time.sleep(25)  # one question per ~25 s keeps within the free tier
        r = requests.post(api.base + "/api/chat", json={"question": q, "history": []}, timeout=200)
        text, _, chk = r.text.partition("\x1e")
        if not check(r.status_code == 200 and len(text) > 20, f"chat answers: {q}", r.text[:120]):
            continue
        c = json.loads(chk) if chk else {}
        if "couldn't answer right now" in text:
            report("WARN", f"chat '{q}': Groq rate limit — rule-based fallback answered")
            continue
        check(c.get("status") in ("ok", "none"), f"chat '{q}': every number matches dashboard data", c.get("text", ""), warn=True)
        if must:
            check(must.lower() in text.lower().replace("’", "'") or "doesn't have" in text.lower(),
                  f"chat '{q}': admits data is missing instead of guessing", text[:160], warn=True)
        if "RVNL" in q:
            check("rashtriya videsh" not in text.lower(), "chat does not invent a ticker expansion", text[:160])


def check_edges(api: Api) -> None:
    print("\n== Edge cases ==")
    for path, want, name in [
        ("/api/stock/NOTAREALSYMBOL", 404, "unknown stock -> 404 with message"),
        ("/api/sentiment/NOTAREALSYMBOL", 404, "unknown sentiment symbol -> 404"),
        ("/api/peers/NOTAREALSYMBOL", 422, "unknown peer target -> 422 with message"),
    ]:
        code, body = api.get(path)
        check(code == want and isinstance(body, dict) and body.get("detail"), name, f"HTTP {code}: {str(body)[:160]}")
    code, s = api.get("/api/stock/yesbank")
    check(code == 200 and s["symbol"] == "YESBANK", "lowercase symbol is normalised")
    code, s = api.get("/api/stock/" + quote("M&M"))
    check(code == 200 and s["symbol"] == "M&M", "symbol with & (M&M) works", f"HTTP {code}")
    code, s = api.get("/api/stock/BAJAJ-AUTO")
    check(code == 200, "symbol with hyphen (BAJAJ-AUTO) works", f"HTTP {code}")
    code, s = api.post("/api/chat", {"question": "   ", "history": []})
    check(code == 400, "empty chat question rejected")
    for prof in ("Conservative", "Balanced", "Growth", "Nonsense"):
        code, st = api.get(f"/api/strategies?profile={prof}")
        if check(code == 200, f"strategies for profile {prof}"):
            rec = next(r for r in st["rows"] if r["key"] == st["recommended"]["key"])
            band = {"Conservative": (0, 12), "Balanced": (10, 25), "Growth": (18, 999)}.get(st["profile"])
            within = band[0] <= rec["vol"] <= band[1]
            check(within or any("Nothing fell inside" in x or "No strategy" in x for x in st["recommended"]["reasons"]),
                  f"recommended strategy fits the {st['profile']} band or says it doesn't", f"±{rec['vol']:.1f}%")
    code, sc = api.post("/api/screener/run", {"scope": "NIFTY 500", "industries": ["Healthcare"],
                                              "filters": [{"field": "pe", "op": "<=", "value": 40},
                                                          {"field": "not_a_field", "op": ">", "value": 1}],
                                              "sort_by": "roe", "limit": 20})
    if check(code == 200 and sc.get("rows") is not None, "screener runs (Healthcare, P/E ≤ 40, bogus field ignored)", str(sc)[:200]):
        check(all(r["pe"] is not None and r["pe"] <= 40 for r in sc["rows"]), "screener: every row satisfies P/E ≤ 40")
        roes = [r["roe"] for r in sc["rows"] if r["roe"] is not None]
        check(roes == sorted(roes, reverse=True), "screener: sorted by ROE high→low")
    code, sc = api.post("/api/screener/run", {"scope": "NIFTY Total Market (750)", "industries": []})
    check(code == 200 and sc.get("needs_confirm"), "large screen asks for confirmation before downloading")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    api = Api(a.base)
    bhav_day, bhav = nse_bhavcopy_latest()
    master = nse_debt_master()
    import csv
    eq = requests.get("https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv", headers=NSE_HDR, timeout=30)
    listed = {r["SYMBOL"] for r in csv.DictReader(io.StringIO(eq.content.decode("latin-1")))}

    p = check_portfolio(api, bhav, bhav_day)
    holdings = [r["symbol"] for r in p.get("rows", [])]
    print("\n== Stocks, scorecard, financials ==")
    for s in holdings:
        check_stock(api, s, True)
    for s in ("INFY", "HDFCBANK"):
        check_stock(api, s, False)
    print("\n== Sentiment ==")
    for s in holdings:
        check_sentiment(api, s)
    check_bonds(api, master)
    print("\n== Peer analysis ==")
    for s in (holdings[:3] if holdings else []) + ["INFY"]:
        check_peers(api, s, listed)
    check_edges(api)
    if not a.no_llm:
        print("\n== AI analyst (LLM) ==")
        for s in holdings:
            check_ai_opinion(api, s)
        check_peer_ai(api, holdings[0] if holdings else "INFY")
        print("\n(waiting 70 s so Groq's free-tier per-minute token budget resets before the chat checks)")
        import time
        time.sleep(70)
        check_chat(api)
    print(f"\nSUMMARY  PASS {results['PASS']}  WARN {results['WARN']}  FAIL {results['FAIL']}")
    sys.exit(1 if results["FAIL"] else 0)


if __name__ == "__main__":
    main()
