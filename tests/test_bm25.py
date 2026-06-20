"""BM25 tests with EXACT hand-computable scores.

Corpus stats (stemming OFF, stopwords OFF):
    N = 4, avgdl = 22 / 4 = 5.5
    doc_len = {d0: 4, d1: 4, d2: 9, d3: 5}

The expected values below are computed in-test from the closed-form BM25
formula with literal integer inputs (NOT by calling the implementation),
so they guard against silent formula drift. Defaults k1=1.5, b=0.75.

Author: Vansh Singh
"""

from __future__ import annotations

import math

import pytest

from searchio.bm25 import BM25

K1 = 1.5
B = 0.75
N = 4
AVGDL = 5.5


def _idf(df: int) -> float:
    return math.log(1 + (N - df + 0.5) / (df + 0.5))


def _term_score(df: int, tf: int, doc_len: int) -> float:
    denom = tf + K1 * (1 - B + B * doc_len / AVGDL)
    return _idf(df) * (tf * (K1 + 1)) / denom


def test_idf_matches_formula(raw_index):
    bm = BM25()
    # "brown" df=4 -> idf = ln(1 + (4-4+0.5)/(4+0.5)) = ln(1 + 0.5/4.5)
    assert bm.idf(N, 4) == pytest.approx(math.log(1 + 0.5 / 4.5), rel=1e-12)
    # "fox" df=2 -> idf = ln(1 + (4-2+0.5)/(2+0.5)) = ln(1 + 2.5/2.5) = ln(2)
    assert bm.idf(N, 2) == pytest.approx(math.log(2.0), rel=1e-12)


def test_idf_non_negative_for_all_df(raw_index):
    bm = BM25()
    for df in range(0, N + 1):
        assert bm.idf(N, df) >= 0.0


def test_term_score_exact_quick_in_d0(raw_index):
    # "quick": df=3. In d0 tf=1, doc_len=4.
    bm = BM25()
    got = bm.term_score(N=N, df=3, tf=1, doc_len=4, avgdl=AVGDL)
    expected = _term_score(df=3, tf=1, doc_len=4)
    assert got == pytest.approx(expected, rel=1e-12)


def test_term_score_exact_quick_in_d3(raw_index):
    # "quick": df=3. In d3 tf=2, doc_len=5.
    bm = BM25()
    got = bm.term_score(N=N, df=3, tf=2, doc_len=5, avgdl=AVGDL)
    expected = _term_score(df=3, tf=2, doc_len=5)
    assert got == pytest.approx(expected, rel=1e-12)


def test_full_score_brown_fox_in_d0(raw_index):
    # Query "brown fox" against d0 = "the quick brown fox" (doc_len=4).
    #   brown: df=4, tf=1   fox: df=2, tf=1
    bm = BM25()
    got = bm.score(raw_index, ["brown", "fox"], 0)
    expected = (
        _term_score(df=4, tf=1, doc_len=4)   # brown
        + _term_score(df=2, tf=1, doc_len=4)  # fox
    )
    assert got == pytest.approx(expected, rel=1e-12)


def test_full_score_brown_fox_in_d2(raw_index):
    # d2 = "the quick brown fox jumps over the lazy dog" (doc_len=9).
    #   brown: df=4, tf=1   fox: df=2, tf=1
    bm = BM25()
    got = bm.score(raw_index, ["brown", "fox"], 2)
    expected = (
        _term_score(df=4, tf=1, doc_len=9)
        + _term_score(df=2, tf=1, doc_len=9)
    )
    assert got == pytest.approx(expected, rel=1e-12)


def test_score_zero_for_missing_term(raw_index):
    bm = BM25()
    # "zebra" not in corpus -> 0 contribution; d1 has no "fox" either.
    assert bm.score(raw_index, ["zebra"], 0) == pytest.approx(0.0)
    assert bm.score(raw_index, ["fox"], 1) == pytest.approx(0.0)


def test_repeated_query_term_counts_once(raw_index):
    bm = BM25()
    one = bm.score(raw_index, ["quick"], 3)
    two = bm.score(raw_index, ["quick", "quick"], 3)
    assert one == pytest.approx(two, rel=1e-12)


def test_search_scores_match_score_method(raw_index):
    bm = BM25()
    ranked = dict(bm.search(raw_index, ["brown", "fox"], top_k=10))
    for doc_id, score in ranked.items():
        assert score == pytest.approx(bm.score(raw_index, ["brown", "fox"], doc_id),
                                      rel=1e-12)


def test_custom_k1_b_changes_score(raw_index):
    base = BM25().score(raw_index, ["fox"], 2)
    tuned = BM25(k1=0.5, b=0.2).score(raw_index, ["fox"], 2)
    assert base != pytest.approx(tuned)


def test_empty_index_scores_zero():
    from searchio.index import InvertedIndex
    bm = BM25()
    empty = InvertedIndex()
    assert bm.score(empty, ["anything"], 0) == 0.0
    assert bm.search(empty, ["anything"]) == []
