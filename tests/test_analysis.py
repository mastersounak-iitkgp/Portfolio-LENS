"""Offline tests for the analysis layer (no network). Run: python -m pytest -q"""
import numpy as np
import pandas as pd

from analysis import metrics, peer_compare, recommendation, sentiment
from broker.base import Holding
from data import bonds


def _series(start, daily_ret, vol, n=252, seed=0):
    rng = np.random.default_rng(seed)
    r = daily_ret + rng.normal(0, vol, n)
    return pd.Series(start * np.cumprod(1 + r), index=pd.bdate_range("2025-01-01", periods=n))


def test_holding_pnl():
    h = Holding("YESBANK", "NSE", 100, 20.0, 15.0, 16.0)
    assert h.invested == 2000 and h.current_value == 1500
    assert round(h.pnl_pct, 1) == -25.0
    assert h.day_change == -100
    assert h.yf_symbol == "YESBANK.NS"


def test_metrics_basic():
    s = pd.Series([100, 110, 99, 120], index=pd.bdate_range("2025-01-01", periods=4))
    assert round(metrics.total_return_pct(s), 1) == 20.0
    assert round(metrics.max_drawdown_pct(s), 1) == -10.0
    assert metrics.risk_label(10) == "Low" and metrics.risk_label(60) == "Very high"


def test_buckets():
    prices = pd.DataFrame({
        "ME": _series(100, 0.0000, 0.03, seed=1),     # flat, very jumpy
        "SAFE_BETTER": _series(100, 0.0015, 0.01, seed=2),
        "RISKY_BETTER": _series(100, 0.0030, 0.032, seed=3),
    })
    t = peer_compare.build_table("ME", prices, None, {})
    b = peer_compare.bucketize(t, "ME")
    assert "SAFE_BETTER" in set(b["safer_better"]["symbol"])
    assert "SAFE_BETTER" not in set(b["slight_risk_better"]["symbol"])


def _bond_df():
    """Synthetic comparison set with the columns data.bonds.load() returns (offline)."""
    return pd.DataFrame([
        {"label": "AAA 7.50% 2031", "ytm_pct": 5.6, "tax_equivalent_yield_pct": 8.0, "indicative_ytm_pct": 5.6,
         "price_volatility_pct": 2.6, "duration": 3.5, "years_left": 4.3, "coupon_pct": 7.5, "rating": "Not stated by NSE"},
        {"label": "BBB 8.90% 2034", "ytm_pct": 5.2, "tax_equivalent_yield_pct": 7.43, "indicative_ytm_pct": 5.2,
         "price_volatility_pct": 3.9, "duration": 5.2, "years_left": 7.2, "coupon_pct": 8.9, "rating": "Not stated by NSE"},
    ])


def test_bonds_tax_equivalent():
    assert round(bonds.tax_equivalent_yield(5.6, 30), 2) == 8.0
    df = _bond_df()
    assert (df["tax_equivalent_yield_pct"] > df["indicative_ytm_pct"]).all()


def test_bond_irr_and_duration_maths():
    from datetime import date
    settle = date(2026, 1, 1)
    # A bond paying 108 in exactly one year, bought at 100 -> 8% yield; modified duration 1/1.08.
    flows = [(date(2027, 1, 1), 108.0)]
    y = bonds.irr(100.0, flows, settle)
    assert abs(y - 8.0) < 0.01
    assert abs(bonds.modified_duration(flows, settle, y) - 1 / 1.08) < 1e-3
    # Pro-rata final coupon: coupon date 1 Oct, maturity 1 Jan -> last coupon covers 92 days.
    cf = bonds.cash_flows(8.0, 1000, date(2028, 1, 1), date(2026, 10, 1))
    assert cf[0] == (date(2026, 10, 1), 80.0) and cf[1] == (date(2027, 10, 1), 80.0)
    assert cf[-1][0] == date(2028, 1, 1) and abs(cf[-1][1] - (1000 + 80 * 92 / 365)) < 1e-9


def test_ex_date_detection_needs_a_coupon_sized_drop():
    idx = pd.bdate_range("2025-11-01", "2026-11-06")
    px = pd.Series(np.linspace(1050, 1120, len(idx)), index=idx)
    drop_at = idx.get_loc(pd.Timestamp("2026-10-01"))
    px.iloc[drop_at:] -= 87.6                                   # ex-interest drop of one coupon
    ex = bonds.detect_ex_date(px, 87.6)
    assert ex["status"] == "ok" and str(ex["ex_date"]) == "2026-10-01"
    flat = pd.Series(np.linspace(1050, 1120, len(idx)), index=idx)   # never drops -> refuse
    assert bonds.detect_ex_date(flat, 87.6)["status"] != "ok"
    sparse = flat.iloc[::40]                                    # too few trades around any drop -> refuse
    assert bonds.detect_ex_date(sparse, 87.6)["status"] != "ok"


def test_filings_xbrl_parsing_and_zero_attributable_fallback():
    from data import filings
    xbrl = """<?xml version="1.0"?><xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
      xmlns:x="urn:t"><xbrli:context id="OneD"><xbrli:entity><xbrli:identifier scheme="s">1</xbrli:identifier>
      </xbrli:entity><xbrli:period><xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate>
      </xbrli:period></xbrli:context>
      <x:RevenueFromOperations contextRef="OneD">48757000000</x:RevenueFromOperations>
      <x:ProfitOrLossAttributableToOwnersOfParent contextRef="OneD">0</x:ProfitOrLossAttributableToOwnersOfParent>
      <x:ProfitLossForPeriod contextRef="OneD">-3941500000</x:ProfitLossForPeriod>
      <x:ExceptionalItemsBeforeTax contextRef="OneD">100000000</x:ExceptionalItemsBeforeTax></xbrli:xbrl>"""
    f = filings._period_figures(filings.parse_xbrl(xbrl), "2026-09-30", 3, "company")
    assert abs(f["revenue"] - 4875.7) < 1e-6
    assert abs(f["profit"] - (-394.15)) < 1e-6 and f["profit_concept"] == "ProfitLossForPeriod"
    assert abs(f["exceptional"] - 10.0) < 1e-6


def test_exceptional_items_are_stated_in_evidence():
    from analysis import evidence
    q = pd.DataFrame({"Revenue": [11000.0, 11300.0], "Net Profit": [-7166.0, 51970.0],
                      "Exceptional": [0.0, 57491.0], "Pre-exceptional PBT": [-7168.0, -5515.0]},
                     index=["Mar 2025", "Mar 2026"])
    texts = [i["text"] for i in evidence._quarter_items(q)]
    assert any("exceptional gain of Rs 57,491 crore" in t and "loss of Rs 5,515 crore" in t for t in texts)


def test_sentiment_finance_words():
    assert sentiment.score_text("Net profit jumps 40% on strong demand") > 0.2
    assert sentiment.score_text("Company wins Rs 500 crore order from NHAI") > 0.2
    assert sentiment.score_text("Stock plunges as lenders allege fraud and default") < -0.2
    res = sentiment.analyze([{"title": "Net profit jumps 40% on strong demand"},
                             {"title": "Board meeting scheduled for next week"}])
    assert res["counts"]["Positive"] == 1 and res["label"] in ("Positive", "Neutral")


def test_verdict_extremes():
    good_info = {"trailingPE": 10, "priceToBook": 1.0, "returnOnEquity": 22, "debtToEquity": 0.2,
                 "profitMargins": 18, "revenueGrowth": 20}
    bad_info = {"trailingPE": None, "trailingEps": -2, "priceToBook": -1, "returnOnEquity": -30,
                "debtToEquity": 4, "profitMargins": -20, "revenueGrowth": -15}
    med = {"pe": 20, "pb": 2.0}
    up = {"last": 120, "dma50": 110, "dma200": 100, "return_6m_pct": 30, "rsi": 60,
          "volatility_pct": 18, "max_drawdown_pct": -8}
    down = {"last": 50, "dma50": 60, "dma200": 80, "return_6m_pct": -40, "rsi": 45,
            "volatility_pct": 65, "max_drawdown_pct": -60}
    pos = {"score": 0.5, "label": "Positive", "items": [1], "counts": {"Positive": 5}}
    neg = {"score": -0.5, "label": "Negative", "items": [1], "counts": {"Negative": 5}}
    assert recommendation.evaluate(good_info, up, med, pos, 5).action == "BUY"
    assert recommendation.evaluate(bad_info, down, med, neg, 5).action == "SELL"


# ---------------------------------------------------------------- anti-hallucination & reasoning
from analysis import ai_analyst, grounding, strategies  # noqa: E402


def test_grounding_flags_invented_numbers():
    src = ("- HCC: return -38.6%, risk 52.3%, P/E 24.3, price ₹17.52\n"
           "- Portfolio: Invested ₹3,54,110 · Value now ₹3,14,582")
    ok = grounding.verify("HCC fell about 39%, swings ±52%, P/E 24.3; portfolio now ₹3.15 lakh.", src)
    assert ok["unverified"] == []
    bad = grounding.verify("HCC has ROE of 18% and a price target of ₹31.", src)
    assert set(bad["unverified"]) == {"18%", "₹31"}  # units must match: 18% is not the ₹17.52 price


def test_grounding_rejects_wrong_money_scale():
    # a ₹145 portfolio must never be reported as ₹145 crore (found in end-to-end testing)
    src = "Invested ₹144.91 · Value now ₹145.50\nAnnual net profit rose to Rs 3,512 crore."
    bad = grounding.verify("You invested ₹145 crore and the portfolio is now ₹146 crore.", src)
    assert set(bad["unverified"]) == {"₹145 crore", "₹146 crore"}
    ok = grounding.verify("You invested ₹144.91; it is worth ₹145.50. Profit was ₹3,512 crore.", src)
    assert ok["unverified"] == []


def test_ai_points_without_citations_are_dropped():
    pts, dropped, _ = ai_analyst._clean_points(
        [{"point": "Profit up", "evidence": ["E2"]}, {"point": "Made up", "evidence": ["E99"]},
         {"point": "No cite", "evidence": []}, "plain string"], {"E1", "E2"})
    assert [p["point"] for p in pts] == ["Profit up"] and dropped == 3


def test_ai_numbers_must_be_in_the_cited_evidence():
    prompt = ("SCORECARD: HOLD (50/100)\nE1. Quarterly revenue rose 24% year-on-year.\n"
              "E2. Return on equity of 8% is average.\n")
    pts, dropped, fixed = ai_analyst._clean_points(
        [{"point": "Revenue grew 24%", "evidence": ["E2"]},          # right number, wrong cite -> corrected
         {"point": "ROE is 8% and score 50/100", "evidence": ["E2"]},  # 50 is in the header -> kept
         {"point": "Margins hit 31%", "evidence": ["E1"]}],            # 31% exists nowhere -> dropped
        {"E1", "E2"}, prompt)
    assert [p["point"] for p in pts] == ["Revenue grew 24%", "ROE is 8% and score 50/100"]
    assert pts[0]["evidence"] == ["E2", "E1"] and fixed == 1 and dropped == 1


def test_final_decision_rule():
    assert ai_analyst.combine("SELL", "SELL", 42, "Medium")["action"] == "SELL"
    # AI leads: scorecard HOLD 48 + AI SELL (medium) -> 0.6*25 + 0.4*48 = 34.2 -> SELL
    r = ai_analyst.combine("HOLD", "SELL", 48, "Medium")
    assert r["action"] == "SELL" and abs(r["score"] - 34.2) < 0.01
    assert ai_analyst.combine("HOLD", "BUY", 55, "Medium")["action"] == "BUY"
    assert ai_analyst.combine("HOLD", "HOLD", 53, "High")["action"] == "HOLD"
    # genuinely opposed views land in the middle -> HOLD
    assert ai_analyst.combine("BUY", "SELL", 66, "Medium")["action"] == "HOLD"
    # guardrail: the AI alone cannot flip a scorecard SELL into BUY
    g = ai_analyst.combine("SELL", "BUY", 30, "High")
    assert g["action"] == "HOLD" and g["agreement"].startswith("Guardrail")
    # an opinion with unverified numbers carries less weight
    weak = {"fact_check": {"verified": [1], "unverified": [1]}, "dropped_uncited": 0}
    assert ai_analyst.combine("HOLD", "SELL", 48, "Medium", weak)["ai_weight"] == 0.3
    assert ai_analyst.combine("SELL", None, 40)["agreement"] == "Scorecard only"


def test_strategies_no_hindsight_and_profiles():
    idx = pd.bdate_range("2025-01-01", periods=252)
    rng = np.random.default_rng(7)
    prices = pd.DataFrame({s: 100 * np.cumprod(1 + rng.normal(m, 0.02, 252)) for s, m in
                           [("A", 0.002), ("B", -0.001), ("C", 0.0005)]}, index=idx)
    bdf = _bond_df()
    strats = strategies.build(prices, {"A": 5000.0, "B": 5000.0}, {"A": ["C"], "B": ["C"]}, {}, bdf, {"B": "SELL"})
    by = {s.key: s for s in strats}
    assert by["trim"].test_return_pct is None          # uses today's signals -> not back-tested
    assert by["conservative"].vol_pct < by["keep"].vol_pct
    assert by["conservative"].income_per_year > 0
    best, reasons = strategies.recommend(strats, "Conservative")
    assert best.vol_pct <= strategies.PROFILES["Conservative"]["max_vol"] and reasons


# ------------------------------------------------------------------ full peer analysis
from analysis import peer_analysis as pa  # noqa: E402
from analysis import peer_discovery, screener  # noqa: E402


def _peer_table():
    prices = pd.DataFrame({
        "ME": _series(100, 0.0000, 0.020, seed=1, n=800),
        "SAFE_WIN": _series(100, 0.0012, 0.008, seed=2, n=800),
        "RISKY_WIN": _series(100, 0.0025, 0.040, seed=3, n=800),
        "RISKY_LOSE": _series(100, -0.0040, 0.040, seed=4, n=800),
    })
    kinds = {"ME": "You", "SAFE_WIN": "Peer stock", "RISKY_WIN": "Peer stock", "RISKY_LOSE": "Peer stock"}
    infos = {"ME": {"trailingPE": 20, "returnOnEquity": 10}, "SAFE_WIN": {"trailingPE": 12, "returnOnEquity": 20},
             "RISKY_WIN": {"trailingPE": 40, "returnOnEquity": 5}, "RISKY_LOSE": {"trailingPE": -5}}
    return pa.build("ME", prices, None, infos, kinds)


def test_peer_grid_categories():
    t = _peer_table()
    alts = pa.classify(t, "ME", "1Y").set_index("symbol")
    assert alts.loc["SAFE_WIN", "cell"] == ("lower", "higher")
    assert alts.loc["RISKY_WIN", "risk_cat"] == "higher"
    assert alts.loc["RISKY_LOSE", "cell"] == ("higher", "lower")
    cells = pa.grid(alts.reset_index())
    assert set(cells) == set(pa.CELL_TITLE)            # all 9 categories always present
    assert "SAFE_WIN" in set(cells[("lower", "higher")]["symbol"])


def test_peer_ratios_and_ranks():
    t = _peer_table().set_index("symbol")
    assert pd.isna(t.loc["RISKY_LOSE", "pe"])           # loss-makers get no P/E, not a "cheap" one
    assert t.loc["SAFE_WIN", "pctl_roe"] > t.loc["ME", "pctl_roe"]
    assert t.loc["SAFE_WIN", "pctl_pe"] > t.loc["RISKY_WIN", "pctl_pe"]   # lower P/E ranks better
    assert t.loc["ME", "ret_3y"] is not None and "peer_score" in t


def test_peer_reasons_are_numbers_from_table():
    t = _peer_table()
    alts = pa.classify(t, "ME", "1Y")
    me = t[t["symbol"] == "ME"].iloc[0]
    text = pa.explain(me, alts[alts["symbol"] == "SAFE_WIN"].iloc[0])
    assert "P/E 12.0 vs 20.0" in text and "ROE 20.0% vs 10.0%" in text


def test_screener_apply_and_validation():
    df = pd.DataFrame({"symbol": list("ABC"), "pe": [10, 30, 15], "roe": [20, 25, 5]})
    out = screener.apply(df, {"filters": [{"field": "pe", "op": "<", "value": 20},
                                          {"field": "roe", "op": ">=", "value": 10},
                                          {"field": "bogus", "op": ">", "value": 1}],
                              "sort_by": "roe"})
    assert list(out["symbol"]) == ["A"]


def test_llm_peer_symbols_are_validated(monkeypatch):
    listed = pd.DataFrame({"symbol": ["HINDPETRO", "BPCL"],
                           "name": ["Hindustan Petroleum Corporation Limited", "Bharat Petroleum Corporation Limited"]})
    monkeypatch.setattr(peer_discovery.universe, "all_listed", lambda: listed)
    assert peer_discovery.resolve_symbol("BPCL.NS", None) == "BPCL"
    assert peer_discovery.resolve_symbol("HPCL", "Hindustan Petroleum Corporation Ltd") == "HINDPETRO"
    assert peer_discovery.resolve_symbol("MADEUP", "Imaginary Wind Ltd") is None


def test_lenders_are_not_peers_of_industrial_companies():
    found = {"candidates": {"SBIN": {"sources": ["AI web search"], "why": "lender"},
                            "INOXWIND": {"sources": ["AI web search", "NSE industry"], "why": "rival"}},
             "dropped": []}
    infos = {"SBIN": {"sector": "Financial Services"}, "INOXWIND": {"sector": "Industrials"}}
    peers, _ = peer_discovery.select_peers("SUZLON", {"sector": "Industrials"}, found, infos, {"SBIN", "INOXWIND"})
    assert peers == ["INOXWIND"] and found["dropped"][0][0] == "SBIN"
