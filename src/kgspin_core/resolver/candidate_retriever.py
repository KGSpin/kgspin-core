"""Cheap candidate-retrieve tier — lexical (BM25) + dense (ANN) + RRF fusion.

This is the second cascade tier: after an exact-alias miss, retrieve the
top-K master candidates for a surface cheaply, before any learned judge.

Design choices (sprint binding revisions)
-----------------------------------------
**ANN / dense library (MAJOR C).** The foundation uses a numpy brute-force
cosine over the master embedding matrix — O(N·d) per query — rather than a
heavy ANN binary dep (FAISS / hnswlib). Justification: (1) the foundation's
master store is small (thousands, not millions, of masters per domain
shard — see the dockerized per-document worker target); brute-force numpy
is well under the cheap-tier latency budget at that scale. (2) it adds no
new binary dependency — numpy is already a runtime dep. (3) the dense tier
is hidden behind :class:`DenseIndex`, an ANN-shaped interface; swapping in
``faiss.IndexFlatIP`` / ``hnswlib`` later is a drop-in with no caller
change. The library decision is therefore *deferred, not made* — we name
FAISS as the intended swap when N crosses ~1e5/shard, and gate that add on
a measured latency regression, not a guess.

**BM25.** Pure-Python Okapi BM25 over tokenized ``search_terms`` — no new
dep (``rank-bm25`` would be one). Linear in corpus size.

**RRF fusion.** Reciprocal Rank Fusion combines the BM25 and dense ranked
lists: ``score(d) = Σ_r 1/(k + rank_r(d))``. Rank-based, so it needs no
score calibration between the two retrievers. ``k=60`` is the standard TREC
default; exposed as a tunable.

Embeddings are injected (``embed_fn``) so callers can wire the real
:class:`kgspin_core.execution.embeddings.EmbeddingEngine` in production and
a deterministic fake in tests — keeping unit tests hermetic and fast (the
real-model smoke path stays opt-in per the repo's LLM-test policy).
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .types import MasterCandidate

logger = logging.getLogger(__name__)

EmbedFn = Callable[[Sequence[str]], np.ndarray]
"""Maps a batch of strings to an (n, d) float32 array of unit-norm rows."""

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class MasterRecord:
    """A master entry indexed for retrieval."""

    master_id: str
    canonical_name: str
    entity_type: str
    search_terms: List[str] = field(default_factory=list)
    """Canonical name + aliases; the searchable surface forms."""
    aliases: List[str] = field(default_factory=list)

    @property
    def index_text(self) -> str:
        return " ".join([self.canonical_name, *self.search_terms])


class _BM25:
    """Okapi BM25 over a static document set. Pure-Python, linear-time."""

    def __init__(self, docs_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs_tokens = docs_tokens
        self.n = len(docs_tokens)
        self.doc_len = [len(d) for d in docs_tokens]
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.df: Dict[str, int] = defaultdict(int)
        self.tf: List[Dict[str, int]] = []
        for toks in docs_tokens:
            freq: Dict[str, int] = defaultdict(int)
            for t in toks:
                freq[t] += 1
            self.tf.append(freq)
            for t in freq:
                self.df[t] += 1
        # idf with the standard BM25 +0.5 smoothing, floored at 0.
        self.idf: Dict[str, float] = {}
        for t, df in self.df.items():
            self.idf[t] = max(0.0, math.log((self.n - df + 0.5) / (df + 0.5) + 1.0))

    def scores(self, query_tokens: List[str]) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float64)
        if not self.n:
            return out
        for i in range(self.n):
            freq = self.tf[i]
            dl = self.doc_len[i]
            denom_norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl) if self.avgdl else self.k1
            s = 0.0
            for t in query_tokens:
                f = freq.get(t, 0)
                if not f:
                    continue
                s += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / (f + denom_norm)
            out[i] = s
        return out


class DenseIndex:
    """ANN-shaped dense index over master embeddings.

    Foundation implementation: numpy brute-force cosine (rows are unit-norm,
    so inner product == cosine). Same call shape as a FAISS ``IndexFlatIP``
    so it can be swapped without touching :class:`CandidateRetriever`.
    """

    def __init__(self, matrix: Optional[np.ndarray]):
        # (n, d) unit-norm float32, or None when no embedder is wired.
        self._matrix = matrix

    @property
    def enabled(self) -> bool:
        return self._matrix is not None and self._matrix.size > 0

    def scores(self, query_vec: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return np.zeros(0, dtype=np.float64)
        # query_vec is unit-norm (1, d); matrix is (n, d).
        return (self._matrix @ query_vec.reshape(-1)).astype(np.float64)


def _rrf_fuse(ranked_lists: List[List[int]], k: int) -> Dict[int, float]:
    """Reciprocal Rank Fusion over lists of doc indices (best-first)."""
    fused: Dict[int, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, doc_idx in enumerate(ranked):
            fused[doc_idx] += 1.0 / (k + rank + 1)  # rank is 0-based
    return fused


class CandidateRetriever:
    """Hybrid BM25 + dense retriever with RRF fusion over a master store.

    Parameters
    ----------
    masters:
        The master records to index.
    embed_fn:
        Optional batch embedder. When None, retrieval is BM25-only (the
        baseline the eval scores the hybrid against).
    rrf_k:
        RRF constant (TREC default 60).
    """

    def __init__(
        self,
        masters: Sequence[MasterRecord],
        *,
        embed_fn: Optional[EmbedFn] = None,
        rrf_k: int = 60,
    ):
        self._masters = list(masters)
        self._rrf_k = rrf_k
        self._embed_fn = embed_fn

        docs_tokens = [_tokenize(m.index_text) for m in self._masters]
        self._bm25 = _BM25(docs_tokens)

        if embed_fn is not None and self._masters:
            matrix = embed_fn([m.index_text for m in self._masters])
            matrix = _l2_normalize(np.asarray(matrix, dtype=np.float32))
            self._dense = DenseIndex(matrix)
        else:
            self._dense = DenseIndex(None)

    @property
    def hybrid_enabled(self) -> bool:
        return self._dense.enabled

    def retrieve(self, surface: str, *, top_k: int = 10) -> List[MasterCandidate]:
        """Return up to ``top_k`` master candidates, most-confident first.

        A non-entity / unmatched surface returns an empty list (BM25 floors
        at 0 for zero-overlap; the dense list is fused but cannot resurrect a
        candidate with no lexical OR semantic signal above the floor)."""
        if not self._masters or not surface.strip():
            return []

        q_tokens = _tokenize(surface)
        bm25_scores = self._bm25.scores(q_tokens)

        ranked_lists: List[List[int]] = []

        bm25_nonzero = [i for i in np.argsort(-bm25_scores) if bm25_scores[i] > 0.0]
        if bm25_nonzero:
            ranked_lists.append(bm25_nonzero)

        dense_nonzero: List[int] = []
        if self._dense.enabled and self._embed_fn is not None:
            q_vec = _l2_normalize(np.asarray(self._embed_fn([surface]), dtype=np.float32))[0]
            dense_scores = self._dense.scores(q_vec)
            # Keep only meaningfully-similar dense hits to avoid the index
            # returning its full population for an out-of-domain surface.
            dense_nonzero = [
                int(i) for i in np.argsort(-dense_scores) if dense_scores[i] >= _DENSE_FLOOR
            ]
            if dense_nonzero:
                ranked_lists.append(dense_nonzero)

        if not ranked_lists:
            return []

        fused = _rrf_fuse(ranked_lists, self._rrf_k)
        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]

        out: List[MasterCandidate] = []
        for doc_idx, score in ordered:
            m = self._masters[doc_idx]
            out.append(
                MasterCandidate(
                    master_id=m.master_id,
                    canonical_name=m.canonical_name,
                    entity_type=m.entity_type,
                    aliases=tuple(m.aliases),
                    score=float(score),
                    provenance="cheap_retrieve",
                )
            )
        return out


_DENSE_FLOOR = 0.35
"""Cosine floor below which a dense hit is treated as no-signal. Conservative
so an out-of-domain surface returns nothing rather than the whole index."""


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
