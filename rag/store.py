"""Hybrid financial document index: BM25 (exact terms) + finance-tuned dense embeddings.

Every document carries metadata so retrieval can be filtered before it is ranked:
  symbol    the stock it is about (None for market-wide / knowledge documents)
  doc_type  news | filing | results | price | analyst | social | profile | fundamentals | peers | macro | knowledge
  exchange  NSE / BSE when the document comes from an exchange
  date      ISO date (used for recency filters and a small freshness boost)
  sentiment {label, score, model} from the finance-specialist sentiment model for that text type

Ranking = reciprocal-rank fusion of the BM25 and dense rankings (Cormack et al., 2009), plus small
boosts for strongly polar finance signals and for recent documents. Everything is local and free:
the index lives in data/cache/rag/, the embedding model runs on this machine.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

DIR = Path(__file__).resolve().parent.parent / "data" / "cache" / "rag"
# Finance-tuned sentence embeddings (BGE fine-tuned on Investopedia / financial QA); general fallback.
EMBED_MODELS = [os.getenv("RAG_EMBED_MODEL", "FinLang/finance-embeddings-investopedia"), "BAAI/bge-small-en-v1.5"]
MAX_DOCS = 30000
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOP = set("the a an and or of to in on for with by at from is are was were be as it its this that than into "
           "over under per vs".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


@lru_cache(maxsize=1)
def embedder():
    """(model, name) — loaded once; None if no model can be loaded (BM25-only mode)."""
    from sentence_transformers import SentenceTransformer
    import torch
    tok = os.getenv("HF_TOKEN") or os.getenv("HF_TOKEN_2") or None
    for name in EMBED_MODELS:
        try:
            m = SentenceTransformer(name, token=tok, device="cuda" if torch.cuda.is_available() else "cpu")
            log.info("RAG embeddings: %s", name)
            return m, name
        except Exception as exc:
            log.warning("embedding model %s unavailable: %s", name, exc)
    return None


def embed(texts: list[str], query: bool = False) -> np.ndarray | None:
    e = embedder()
    if e is None or not texts:
        return None
    model, name = e
    if query and "bge" in name.lower():
        texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
    return model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False).astype(np.float32)


def doc_id(text: str, symbol: str | None, doc_type: str) -> str:
    return hashlib.sha1(f"{symbol}|{doc_type}|{text}".encode("utf-8")).hexdigest()[:16]


class Store:
    def __init__(self, path: Path = DIR):
        self.path = path
        self.lock = threading.RLock()
        self.docs: list[dict] = []
        self.ids: dict[str, int] = {}
        self.emb: np.ndarray | None = None
        self._bm25 = None
        self._load()

    # ---------------------------------------------------------------- persistence
    def _load(self):
        f, e = self.path / "docs.jsonl", self.path / "emb.npy"
        if not f.exists():
            return
        try:
            self.docs = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.emb = np.load(e) if e.exists() else None
            if self.emb is not None and len(self.emb) != len(self.docs):
                self.emb = None
            self.ids = {d["id"]: i for i, d in enumerate(self.docs)}
        except Exception as exc:
            log.warning("RAG index unreadable (%s); starting empty", exc)
            self.docs, self.ids, self.emb = [], {}, None

    def save(self):
        with self.lock:
            self.path.mkdir(parents=True, exist_ok=True)
            (self.path / "docs.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in self.docs),
                                                  encoding="utf-8")
            if self.emb is not None:
                np.save(self.path / "emb.npy", self.emb)

    # ---------------------------------------------------------------- writing
    def upsert(self, docs: list[dict], save: bool = True) -> int:
        """Add new documents (same text+symbol+type = same document). Returns how many were new."""
        new = []
        with self.lock:
            for d in docs:
                text = (d.get("text") or "").strip()
                if len(text) < 12:
                    continue
                did = doc_id(text, d.get("symbol"), d.get("doc_type", "other"))
                if did in self.ids:
                    pos = self.ids[did]
                    if pos < len(self.docs):  # already stored: refresh its metadata (e.g. newer sentiment)
                        self.docs[pos].update({k: v for k, v in d.items() if v is not None and k != "text"})
                    continue  # (else: a duplicate inside this same batch)
                d = {**d, "id": did, "text": text, "added": datetime.now().isoformat(timespec="seconds")}
                self.ids[did] = len(self.docs) + len(new)
                new.append(d)
            if not new:
                return 0
            vecs = embed([f"{d.get('title', '')} {d['text']}".strip() for d in new])
            self.docs.extend(new)
            if vecs is not None:
                if self.emb is None and len(self.docs) == len(new):
                    self.emb = vecs
                elif self.emb is not None:
                    self.emb = np.vstack([self.emb, vecs])
            if self.emb is not None and len(self.emb) != len(self.docs):  # re-embed everything once
                self.emb = embed([f"{d.get('title', '')} {d['text']}".strip() for d in self.docs])
            self._bm25 = None
            self._trim()
        if save:
            self.save()
        return len(new)

    def _trim(self):
        if len(self.docs) <= MAX_DOCS:
            return
        keep = sorted(range(len(self.docs)), key=lambda i: (self.docs[i].get("doc_type") == "knowledge",
                                                            self.docs[i].get("added", "")), reverse=True)[:MAX_DOCS]
        keep.sort()
        self.docs = [self.docs[i] for i in keep]
        if self.emb is not None:
            self.emb = self.emb[keep]
        self.ids = {d["id"]: i for i, d in enumerate(self.docs)}

    # ---------------------------------------------------------------- reading
    def bm25(self):
        if self._bm25 is None and self.docs:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi([tokenize(f"{d.get('symbol') or ''} {d.get('title', '')} {d['text']}")
                                    for d in self.docs])
        return self._bm25

    def count(self, symbol: str | None = None, doc_type: str | None = None) -> int:
        return sum(1 for d in self.docs if (symbol is None or d.get("symbol") == symbol)
                   and (doc_type is None or d.get("doc_type") == doc_type))

    def search(self, query: str, symbols: list[str] | None = None, doc_types: list[str] | None = None,
               days: int | None = None, k: int = 6, include_general: bool = True,
               max_per_type: int | None = None) -> list[dict]:
        """Filtered hybrid search. With `symbols`, market-wide and knowledge documents are still
        eligible when include_general is True (so concept questions about a stock find definitions)."""
        with self.lock:
            if not self.docs:
                return []
            n = len(self.docs)
            mask = np.ones(n, dtype=bool)
            syms = {s.upper() for s in symbols or []}
            types = set(doc_types or [])
            cutoff = None
            if days:
                cutoff = (datetime.now().timestamp() - days * 86400)
            for i, d in enumerate(self.docs):
                s = (d.get("symbol") or "").upper()
                # "general" = market-wide or reference text; a company filing whose symbol could not be
                # mapped (e.g. a BSE-only scrip) is not general and must not answer a question about another stock
                general = not s and d.get("doc_type") in ("knowledge", "macro")
                if syms and s not in syms and not (include_general and general):
                    mask[i] = False
                elif types and d.get("doc_type") not in types:
                    mask[i] = False
                elif cutoff and d.get("date") and d.get("doc_type") != "knowledge":
                    try:
                        if datetime.fromisoformat(d["date"][:19]).timestamp() < cutoff:
                            mask[i] = False
                    except ValueError:
                        pass
            idx = np.flatnonzero(mask)
            if not len(idx):
                return []
            ranks: dict[int, float] = {}
            # lexical
            bm = self.bm25().get_scores(tokenize(query))[idx]
            for r, j in enumerate(np.argsort(-bm)[:50]):
                if bm[j] > 0:
                    ranks[idx[j]] = ranks.get(idx[j], 0) + 1 / (60 + r + 1)
            # dense
            if self.emb is not None:
                q = embed([query], query=True)
                if q is not None:
                    sim = self.emb[idx] @ q[0]
                    for r, j in enumerate(np.argsort(-sim)[:50]):
                        ranks[idx[j]] = ranks.get(idx[j], 0) + 1 / (60 + r + 1)
                        self.docs[idx[j]]["_sim"] = float(sim[j])
            now = datetime.now().timestamp()
            scored = []
            for i, base in ranks.items():
                d = self.docs[i]
                pol = abs((d.get("sentiment") or {}).get("score") or 0)
                fresh = 0.0
                if d.get("date") and d.get("doc_type") != "knowledge":
                    try:
                        age_days = (now - datetime.fromisoformat(d["date"][:19]).timestamp()) / 86400
                        fresh = 0.003 * math.exp(-max(age_days, 0) / 30)
                    except ValueError:
                        pass
                if syms and (d.get("symbol") or "").upper() in syms:
                    base += 0.004  # a document about the asked stock beats a general one
                scored.append((base + 0.002 * pol + fresh, i))
            scored.sort(reverse=True)
            if max_per_type:  # diversity: e.g. news AND filings AND results, not eight headlines
                seen: dict[str, int] = {}
                picked = []
                for sc, i in scored:
                    t = self.docs[i].get("doc_type")
                    if seen.get(t, 0) < max_per_type:
                        picked.append((sc, i))
                        seen[t] = seen.get(t, 0) + 1
                    if len(picked) == k:
                        break
                scored = picked
            out = []
            for sc, i in scored[:k]:
                d = {k2: v for k2, v in self.docs[i].items() if not k2.startswith("_")}
                d["relevance"] = round(sc * 1000, 2)
                out.append(d)
            return out


_STORE: Store | None = None
_LOCK = threading.Lock()


def store() -> Store:
    global _STORE
    with _LOCK:
        if _STORE is None:
            _STORE = Store()
        return _STORE
