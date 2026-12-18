"""Hybrid retrieval: dense (Gemini embeddings + FAISS) + sparse (BM25), fused with RRF or weighted scores."""
from __future__ import annotations

import re
import threading
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from .config import Settings
from .store import Chunk, VectorStore

_TOKEN = re.compile(r"\w+", re.UNICODE)
_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was", "were",
    "be", "been", "it", "this", "that", "these", "those", "as", "at", "by", "from", "what", "which",
    "who", "how", "do", "does", "did", "i", "you", "we", "they", "he", "she",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None

    def to_dict(self, idx: int) -> dict:
        return {
            "n": idx,
            "source": self.chunk.doc_name,
            "page": self.chunk.page,
            "text": self.chunk.text,
            "score": round(self.score, 4),
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
        }


class HybridRetriever:
    def __init__(self, store: VectorStore, client, settings: Settings):
        self.store, self.client, self.s = store, client, settings
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: list[int] = []
        self._sig: Optional[tuple[int, int]] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ BM25 lifecycle
    def _ensure_bm25(self) -> None:
        with self._lock:
            sig = self.store.signature()
            if sig == self._sig:
                return
            rows = self.store.all_texts()
            self._bm25_ids = [r[0] for r in rows]
            self._bm25 = BM25Okapi([tokenize(t) or ["_"] for _, t in rows]) if rows else None
            self._sig = sig

    def _has_vectors(self) -> bool:
        if type(self.store) is VectorStore:
            with self.store.lock:
                self.store._ensure_open()
                return int(self.store.index.ntotal) > 0
        return int(self.store.stats()["vectors"]) > 0

    def _sparse(self, query: str, k: int) -> list[tuple[int, float]]:
        self._ensure_bm25()
        tokens = tokenize(query)
        if self._bm25 is None or not tokens or k <= 0:
            return []
        idf = self._bm25.idf
        counts: dict[str, int] = {}
        has_duplicates = False
        for token in tokens:
            if token not in idf:
                continue
            if token in counts:
                counts[token] += 1
                has_duplicates = True
            else:
                counts[token] = 1
        if not counts:
            return []
        if not has_duplicates:
            scores = self._bm25.get_scores(list(counts))
        else:
            groups: dict[int, list[str]] = {}
            for token, count in counts.items():
                groups.setdefault(count, []).append(token)
            scores = None
            for count, group_tokens in groups.items():
                part = self._bm25.get_scores(group_tokens)
                if count != 1:
                    part = part * count
                scores = part if scores is None else scores + part
        positive = np.flatnonzero(scores > 0)
        if positive.size == 0:
            return []
        if positive.size > k:
            positive_scores = scores[positive]
            top_idx = np.argpartition(-positive_scores, k - 1)[:k]
            order = positive[top_idx[np.argsort(-positive_scores[top_idx])]]
        else:
            order = positive[np.argsort(-scores[positive])]
        return [(self._bm25_ids[int(i)], float(scores[i])) for i in order]

    def _dense(self, query: str, k: int) -> list[tuple[int, float]]:
        if not self._has_vectors():
            return []
        qvec = self.client.embed([query], "RETRIEVAL_QUERY")[0]
        return self.store.search(qvec, k)

    # ------------------------------------------------------------------ public
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        fusion: Optional[str] = None,
    ) -> list[Hit]:
        if top_k is None:
            top_k = self.s.top_k
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be a positive integer")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if alpha is None:
            alpha = self.s.alpha
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise ValueError("alpha must be numeric")
        alpha = float(alpha)
        if not math.isfinite(alpha):
            raise ValueError("alpha must be finite")
        if alpha < 0.0 or alpha > 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0")

        if fusion is None:
            fusion = self.s.fusion
        if not isinstance(fusion, str):
            raise ValueError("fusion must be 'rrf' or 'weighted'")
        fusion = fusion.strip().lower()
        if fusion not in {"rrf", "weighted"}:
            raise ValueError("fusion must be 'rrf' or 'weighted'")
        fetch_k = max(top_k * self.s.candidate_multiplier, 20)

        dense = self._dense(query, fetch_k) if alpha > 0 else []
        sparse = self._sparse(query, fetch_k) if alpha < 1 else []

        d_rank = {cid: r for r, (cid, _) in enumerate(dense, 1)}
        s_rank = {cid: r for r, (cid, _) in enumerate(sparse, 1)}
        d_score, s_score = dict(dense), dict(sparse)
        candidates = set(d_rank) | set(s_rank)

        fused: dict[int, float] = {}
        if fusion == "weighted":
            def norm(m: dict[int, float]) -> dict[int, float]:
                if not m:
                    return {}
                lo, hi = min(m.values()), max(m.values())
                return {k: (v - lo) / (hi - lo) if hi > lo else 1.0 for k, v in m.items()}

            dn, sn = norm(d_score), norm(s_score)
            for cid in candidates:
                fused[cid] = alpha * dn.get(cid, 0.0) + (1 - alpha) * sn.get(cid, 0.0)
        else:  # Reciprocal Rank Fusion
            k_rrf = self.s.rrf_k
            for cid in candidates:
                fused[cid] = (
                    alpha * (1 / (k_rrf + d_rank[cid]) if cid in d_rank else 0.0)
                    + (1 - alpha) * (1 / (k_rrf + s_rank[cid]) if cid in s_rank else 0.0)
                )

        top = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        chunks = self.store.get_chunks([cid for cid, _ in top])
        return [
            Hit(
                chunk=chunks[cid],
                score=score,
                dense_score=d_score.get(cid),
                dense_rank=d_rank.get(cid),
                bm25_score=s_score.get(cid),
                bm25_rank=s_rank.get(cid),
            )
            for cid, score in top
            if cid in chunks
        ]
