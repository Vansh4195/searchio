"""BM25 ranking.

Standard Robertson/Sparck-Jones BM25 using the "plus" IDF form that is
guaranteed non-negative and matches Lucene/Elasticsearch:

    idf(t)   = ln( 1 + (N - df + 0.5) / (df + 0.5) )

    score(d) = sum over query terms t of
                 idf(t) * ( f(t,d) * (k1 + 1) )
                          / ( f(t,d) + k1 * (1 - b + b * |d| / avgdl) )

Defaults: k1 = 1.5, b = 0.75.

The scorer is a pure function of index statistics so unit tests can
hand-compute and assert exact floats.

Author: Vansh Singh
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from .index import InvertedIndex


@dataclass(frozen=True)
class BM25:
    """A pure BM25 scorer parameterized by ``k1`` and ``b``."""

    k1: float = 1.5
    b: float = 0.75

    def idf(self, N: int, df: int) -> float:
        """Lucene-style non-negative IDF."""
        return math.log(1 + (N - df + 0.5) / (df + 0.5))

    def term_score(self, *, N: int, df: int, tf: int,
                   doc_len: int, avgdl: float) -> float:
        """BM25 contribution of a single (term, doc) pair."""
        if tf == 0:
            return 0.0
        idf = self.idf(N, df)
        denom = tf + self.k1 * (1 - self.b + self.b * doc_len / avgdl)
        return idf * (tf * (self.k1 + 1)) / denom

    def score(self, index: InvertedIndex, query_terms: Iterable[str],
              doc_id: int) -> float:
        """Total BM25 score of ``doc_id`` for ``query_terms``."""
        if index.N == 0:
            return 0.0
        avgdl = index.avgdl
        dl = index.doc_len.get(doc_id)
        if dl is None:
            return 0.0
        total = 0.0
        # A repeated query term should count once per posting -> dedupe.
        for term in set(query_terms):
            post = index.posting(term, doc_id)
            if post is None:
                continue
            total += self.term_score(
                N=index.N, df=index.df(term), tf=post.tf,
                doc_len=dl, avgdl=avgdl,
            )
        return total

    def search(self, index: InvertedIndex, query_terms: Iterable[str],
               top_k: int = 10,
               restrict: set[int] | None = None) -> list[tuple[int, float]]:
        """Ranked retrieval via term-at-a-time accumulation.

        Only touches the docs in the relevant posting lists (never scans
        the whole corpus). Returns ``(doc_id, score)`` pairs sorted by
        descending score, with a deterministic tie-break by ascending
        doc_id.

        Args:
            restrict: If given, only score docs whose id is in this set
                (used to BM25-rank a boolean/phrase result set).
        """
        if index.N == 0:
            return []
        avgdl = index.avgdl
        scores: dict[int, float] = defaultdict(float)
        for term in set(query_terms):
            plist = index.postings.get(term)
            if not plist:
                continue
            idf = self.idf(index.N, len(plist))
            for doc_id, post in plist.items():
                if restrict is not None and doc_id not in restrict:
                    continue
                dl = index.doc_len[doc_id]
                denom = post.tf + self.k1 * (1 - self.b + self.b * dl / avgdl)
                scores[doc_id] += idf * (post.tf * (self.k1 + 1)) / denom

        # If a restrict set was given but contributed no scoring terms
        # (e.g. a pure NOT query), surface those docs with score 0 so the
        # caller still gets the matching documents back.
        if restrict is not None:
            for doc_id in restrict:
                scores.setdefault(doc_id, 0.0)

        if not scores:
            return []
        # heapq.nlargest with a tie-break key of (score, -doc_id): higher
        # score first, lower doc_id first on ties.
        ranked = heapq.nlargest(
            top_k, scores.items(), key=lambda kv: (kv[1], -kv[0])
        )
        return ranked
