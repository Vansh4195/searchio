"""Ranking-order tests on the fixed known corpus.

The orders asserted here were verified independently against the BM25
formula (see test_bm25.py for the exact-score derivation). They encode
the *relative ordering* the engine must produce, plus the deterministic
tie-break.

Corpus:
    d0: "the quick brown fox"
    d1: "the lazy brown dog"
    d2: "the quick brown fox jumps over the lazy dog"
    d3: "quick brown foxes are quick"

Author: Vansh Singh
"""

from __future__ import annotations

from searchio.bm25 import BM25


def _order(index, terms):
    return [doc_id for doc_id, _ in BM25().search(index, terms, top_k=10)]


def test_quick_ranking(raw_index):
    # d3 has tf=2 in a short doc -> top; d2 is long -> last.
    assert _order(raw_index, ["quick"]) == [3, 0, 2]


def test_quick_brown_ranking(raw_index):
    assert _order(raw_index, ["quick", "brown"]) == [3, 0, 2, 1]


def test_brown_fox_ranking(raw_index):
    # d0 (short, both terms) beats d2 (long, both terms); d1 and d3 only
    # have "brown" -> lower; d1 (len 4) just edges out d3 (len 5).
    assert _order(raw_index, ["brown", "fox"]) == [0, 2, 1, 3]


def test_lazy_dog_ranking(raw_index):
    # Only d1 and d2 contain both terms.
    assert _order(raw_index, ["lazy", "dog"]) == [1, 2]


def test_quick_fox_ranking(raw_index):
    # d3 has "quick" but no "fox" (no stemming) -> still ranked last.
    assert _order(raw_index, ["quick", "fox"]) == [0, 2, 3]


def test_top_k_truncates(raw_index):
    top2 = BM25().search(raw_index, ["quick", "brown"], top_k=2)
    assert [d for d, _ in top2] == [3, 0]


def test_scores_descending(raw_index):
    ranked = BM25().search(raw_index, ["quick", "brown"], top_k=10)
    scores = [s for _, s in ranked]
    assert scores == sorted(scores, reverse=True)


def test_deterministic_tie_break_by_doc_id():
    # Two identical docs -> identical scores -> lower doc_id ranks first.
    from searchio.config import IndexConfig
    from searchio.corpus import documents_from_texts
    from searchio.index import InvertedIndex

    cfg = IndexConfig(use_stopwords=False, use_stemming=False)
    idx = InvertedIndex.build(
        documents_from_texts(["alpha beta", "alpha beta", "alpha beta"]), cfg
    )
    ranked = BM25().search(idx, ["alpha"], top_k=10)
    scores = [s for _, s in ranked]
    assert scores[0] == scores[1] == scores[2]
    assert [d for d, _ in ranked] == [0, 1, 2]


def test_stemming_brings_in_foxes(full_index):
    # With stemming on, "fox" query also matches d3 ("foxes").
    order = _order(full_index, ["fox"])
    assert 3 in order
