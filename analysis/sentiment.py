"""Headline sentiment with FinBERT — a finance-domain language model from Hugging Face.

Model: ProsusAI/finbert (https://huggingface.co/ProsusAI/finbert), BERT further
trained on financial news (Financial PhraseBank). For each headline it outputs
P(positive), P(negative), P(neutral); we use  score = P(positive) − P(negative)
in [-1, 1].  It understands finance phrasing that general sentiment tools miss,
e.g. "hits lower circuit", "NPA ratio falls", "margin pressure".

The model (~440 MB) downloads once to the Hugging Face cache and runs on the GPU
if one is available, otherwise on CPU. If transformers/torch aren't installed or
the download fails, we fall back to VADER with a finance word list so the app
keeps working. Override the model with SENTIMENT_MODEL=<hf-model-id>.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache

log = logging.getLogger(__name__)

HF_MODEL = os.getenv("SENTIMENT_MODEL", "ProsusAI/finbert")

# Three finance-specialist models, each used for the kind of text it was trained on:
#   news      ProsusAI/finbert                      financial news (Reuters TRC2 + Financial PhraseBank)
#   corporate yiyanghkust/finbert-tone              10-K/10-Q filings, earnings calls, analyst reports
#   social    StephanAkkerman/FinTwitBERT-sentiment finance tweets / StockTwits (retail-investor language)
SPECIALISTS = {
    "news": HF_MODEL,
    "corporate": os.getenv("SENTIMENT_MODEL_CORPORATE", "yiyanghkust/finbert-tone"),
    "social": os.getenv("SENTIMENT_MODEL_SOCIAL", "StephanAkkerman/FinTwitBERT-sentiment"),
}
# evidence source -> specialist
ROUTE = {"news": "news", "price": "news", "financials": "corporate", "analysts": "corporate",
         "filings": "corporate", "social": "social"}
# every model's labels mapped onto positive / negative / neutral
_LABELS = {"positive": "positive", "negative": "negative", "neutral": "neutral",
           "bullish": "positive", "bearish": "negative"}

FINANCE_LEXICON = {  # used only by the VADER fallback
    "surge": 2.5, "surges": 2.5, "soar": 2.5, "soars": 2.5, "rally": 2.2, "rallies": 2.2,
    "jump": 1.8, "jumps": 1.8, "gain": 1.5, "gains": 1.5, "rise": 1.3, "rises": 1.3,
    "upgrade": 2.2, "upgrades": 2.2, "outperform": 2.0, "beat": 1.8, "beats": 1.8,
    "record": 1.2, "profit": 1.2, "bullish": 2.5, "buy": 1.5, "wins": 1.5, "bags": 1.5,
    "approval": 1.5, "turnaround": 2.0, "dividend": 1.2, "upside": 1.8, "breakout": 1.8,
    "plunge": -2.8, "plunges": -2.8, "crash": -3.0, "slump": -2.5, "slumps": -2.5,
    "fall": -1.5, "falls": -1.5, "drop": -1.5, "drops": -1.5, "decline": -1.5, "declines": -1.5,
    "tumble": -2.3, "tumbles": -2.3, "sink": -2.0, "sinks": -2.0, "downgrade": -2.3,
    "downgrades": -2.3, "loss": -1.8, "losses": -1.8, "bearish": -2.5, "sell": -1.5,
    "default": -3.0, "fraud": -3.2, "probe": -2.0, "penalty": -2.0, "insolvency": -3.0,
    "bankruptcy": -3.2, "dues": -1.2, "underperform": -2.0, "miss": -1.5, "misses": -1.5,
    "weak": -1.8, "pledge": -1.5, "resigns": -1.5,
}


def _hf_token():
    return os.getenv("HF_TOKEN") or os.getenv("HF_TOKEN_2") or None


@lru_cache(maxsize=4)
def _model(model_id: str):
    """Load one Hugging Face classifier once per process. Returns None if unavailable."""
    try:
        import torch
        from transformers import logging as hf_logging
        from transformers import pipeline

        hf_logging.set_verbosity_error()
        device = 0 if torch.cuda.is_available() else -1
        tok = _hf_token()
        try:
            clf = pipeline("text-classification", model=model_id, top_k=None, device=device, token=tok)
        except ValueError:
            # finbert-tone's config.json has no model_type: load it as the BERT classifier it is
            from transformers import BertForSequenceClassification, BertTokenizer
            m = BertForSequenceClassification.from_pretrained(model_id, token=tok)
            t = BertTokenizer.from_pretrained(model_id, token=tok)
            if model_id == "yiyanghkust/finbert-tone":  # label order from the model card
                m.config.id2label = {0: "neutral", 1: "positive", 2: "negative"}
            clf = pipeline("text-classification", model=m, tokenizer=t, top_k=None, device=device)
        log.info("Loaded %s on %s", model_id, "GPU" if device == 0 else "CPU")
        return clf
    except Exception as exc:
        log.warning("%s unavailable (%s)", model_id, exc)
        return None


def _finbert():
    return _model(HF_MODEL)


@lru_cache(maxsize=1)
def _vader():
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer
        try:
            sia = SentimentIntensityAnalyzer()
        except LookupError:
            import nltk
            nltk.download("vader_lexicon", quiet=True)
            sia = SentimentIntensityAnalyzer()
        sia.lexicon.update(FINANCE_LEXICON)
        return sia
    except Exception:
        return None


def engine_name() -> str:
    if _finbert() is None:
        return "VADER + finance word list"
    return ("Finance specialists (Hugging Face): " + ", ".join(
        f"{k} → {m}" for k, m in SPECIALISTS.items() if _model(m) is not None))


def _norm(out: list[dict]) -> dict:
    p = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
    for d in out:
        k = _LABELS.get(d["label"].lower().replace("label_", ""))
        if k:
            p[k] += d["score"]
    return p


def score_texts(texts: list[str], kind: str = "news") -> list[dict]:
    """Return [{score, probs, model}] per text; score = P(positive) - P(negative) in [-1, 1].

    `kind` picks the specialist: "news", "corporate" or "social" (falls back to news FinBERT, then VADER)."""
    if not texts:
        return []
    for model_id in dict.fromkeys([SPECIALISTS.get(kind, HF_MODEL), HF_MODEL]):
        clf = _model(model_id)
        if clf is None:
            continue
        try:
            outs = clf(list(texts), batch_size=16, truncation=True, max_length=256 if kind == "corporate" else 128)
            res = []
            for out in outs:
                p = _norm(out)
                res.append({"score": p["positive"] - p["negative"], "probs": p, "model": model_id})
            return res
        except Exception as exc:
            log.warning("%s inference failed (%s)", model_id, exc)
    sia = _vader()
    res = []
    for t in texts:
        if sia is not None:
            s = sia.polarity_scores(t)["compound"]
        else:
            raw = sum(w for k, w in FINANCE_LEXICON.items() if k in t.lower())
            s = max(-1.0, min(1.0, raw / 4))
        res.append({"score": s, "probs": None, "model": "VADER"})
    return res


def score_text(text: str) -> float:
    return score_texts([text])[0]["score"]


def label(score: float) -> str:
    if score >= 0.15:
        return "Positive"
    if score <= -0.15:
        return "Negative"
    return "Neutral"


# How much each source counts in the all-data sentiment (renormalised over the
# sources that actually have evidence for a given stock).
SOURCE_WEIGHTS = {"news": 0.30, "financials": 0.25, "price": 0.15, "analysts": 0.15, "filings": 0.10, "social": 0.05}


def analyze_all(evidence: list[dict]) -> dict:
    """Score every evidence item and fuse them into one sentiment.

    Returns {score, label, sources: {src: {score, label, n, n_scored}}, items, engine}.
    """
    to_score = [e for e in evidence if e["method"] == "finbert"]
    scored_map = {}
    for kind in dict.fromkeys(ROUTE.values()):  # each source scored by its specialist model
        batch = [e for e in to_score if ROUTE.get(e["source"], "news") == kind]
        for e, s in zip(batch, score_texts([e["text"] for e in batch], kind)):
            scored_map[id(e)] = s

    items = []
    for e in evidence:
        if e["method"] == "finbert":
            s = scored_map[id(e)]
            items.append({**e, "score": s["score"], "probs": s["probs"], "label": label(s["score"]),
                          "model": s.get("model")})
        elif e["method"] == "rule":
            items.append({**e, "score": e["rule_score"], "probs": None, "label": label(e["rule_score"])})
        else:
            items.append({**e, "score": None, "probs": None, "label": "Routine"})

    sources = {}
    for src in SOURCE_WEIGHTS:
        its = [x for x in items if x["source"] == src]
        sc = [x for x in its if x["score"] is not None]
        if not sc:
            sources[src] = {"score": None, "label": "No data", "n": len(its), "n_scored": 0}
            continue
        if src == "news":  # newest first -> linearly decaying weights
            w = [1 - i / (len(sc) + 1) for i in range(len(sc))]
        else:
            w = [1.0] * len(sc)
        avg = sum(wi * x["score"] for wi, x in zip(w, sc)) / sum(w)
        sources[src] = {"score": avg, "label": label(avg), "n": len(its), "n_scored": len(sc)}

    have = {k: v for k, v in sources.items() if v["score"] is not None}
    wsum = sum(SOURCE_WEIGHTS[k] for k in have)
    overall = sum(SOURCE_WEIGHTS[k] * v["score"] for k, v in have.items()) / wsum if wsum else 0.0
    return {"score": overall, "label": label(overall) if have else "No data", "sources": sources,
            "items": items, "engine": engine_name(), "coverage": f"{len(have)}/{len(SOURCE_WEIGHTS)} sources"}


def analyze(headlines: list[dict]) -> dict:
    scores = score_texts([h["title"] for h in headlines])
    scored = [{**h, "score": s["score"], "probs": s["probs"], "label": label(s["score"])}
              for h, s in zip(headlines, scores)]
    if not scored:
        return {"score": 0.0, "label": "No news", "items": [], "counts": {}, "engine": engine_name()}
    # Newer headlines matter more: linearly decaying weights (list is newest-first).
    n = len(scored)
    weights = [1 - i / (n + 1) for i in range(n)]
    avg = sum(w * x["score"] for w, x in zip(weights, scored)) / sum(weights)
    counts = {k: sum(1 for x in scored if x["label"] == k) for k in ("Positive", "Neutral", "Negative")}
    return {"score": avg, "label": label(avg), "items": scored, "counts": counts, "engine": engine_name()}
