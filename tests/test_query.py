"""Query tests: boolean AND/OR/NOT, phrases, grouping, and the engine
auto-mode that BM25-ranks boolean results.

Corpus (stemming OFF for predictable terms unless noted):
    d0: "the quick brown fox"
    d1: "the lazy brown dog"
    d2: "the quick brown fox jumps over the lazy dog"
    d3: "quick brown foxes are quick"

Author: Vansh Singh
"""

from __future__ import annotations

import pytest

from searchio.config import IndexConfig
from searchio.corpus import documents_from_texts
from searchio.engine import SearchEngine
from searchio.index import InvertedIndex
from searchio.query import (
    QueryParseError,
    is_boolean_query,
    parse_query,
)
from searchio.tokenizer import Tokenizer

CORPUS = [
    "the quick brown fox",
    "the lazy brown dog",
    "the quick brown fox jumps over the lazy dog",
    "quick brown foxes are quick",
]
RAW = IndexConfig(use_stopwords=False, use_stemming=False)


@pytest.fixture()
def idx():
    return InvertedIndex.build(documents_from_texts(CORPUS), RAW)


@pytest.fixture()
def tok():
    return Tokenizer(RAW)


def _eval(query, idx, tok):
    return parse_query(query, tok).evaluate(idx)


# ---- boolean detection ---------------------------------------------------

def test_is_boolean_detection():
    assert is_boolean_query("brown AND fox")
    assert is_boolean_query('"brown fox"')
    assert is_boolean_query("(brown OR dog)")
    assert is_boolean_query("brown NOT dog")
    assert not is_boolean_query("brown fox")
    assert not is_boolean_query("quick brown dog")


# ---- AND / OR / NOT ------------------------------------------------------

def test_and(idx, tok):
    # quick AND fox -> d0, d2
    assert _eval("quick AND fox", idx, tok) == {0, 2}


def test_implicit_and(idx, tok):
    # space == AND in boolean mode (this query has an operator already)
    assert _eval("quick fox", idx, tok) == {0, 2}


def test_or(idx, tok):
    # quick OR lazy -> d0, d2, d3 (quick) | d1, d2 (lazy) = {0,1,2,3}
    assert _eval("quick OR lazy", idx, tok) == {0, 1, 2, 3}


def test_not(idx, tok):
    # brown AND NOT dog -> brown in all; remove docs with dog (d1, d2)
    assert _eval("brown AND NOT dog", idx, tok) == {0, 3}


def test_pure_not(idx, tok):
    # NOT fox -> all docs minus those with fox (d0, d2) = {1, 3}
    assert _eval("NOT fox", idx, tok) == {1, 3}


def test_grouping_precedence(idx, tok):
    # quick AND (lazy OR dog) -> quick:{0,2,3} & (lazy{1,2}|dog{1,2}) = {2}
    assert _eval("quick AND (lazy OR dog)", idx, tok) == {2}


def test_or_lower_precedence_than_and(idx, tok):
    # fox OR lazy AND dog == fox OR (lazy AND dog)
    #   fox:{0,2} | (lazy{1,2} & dog{1,2}) = {0,2} | {1,2} = {0,1,2}
    assert _eval("fox OR lazy AND dog", idx, tok) == {0, 1, 2}


# ---- phrases -------------------------------------------------------------

def test_phrase_brown_fox(idx, tok):
    # "brown fox" adjacent: d0 (brown@2 fox@3), d2 (brown@2 fox@3).
    # d1 has brown but no fox; d3 has brown but "foxes" (no stemming).
    assert _eval('"brown fox"', idx, tok) == {0, 2}


def test_phrase_quick_brown(idx, tok):
    # "quick brown": d0 (q@1 b@2), d2 (q@1 b@2), d3 (q@0 b@1).
    assert _eval('"quick brown"', idx, tok) == {0, 2, 3}


def test_phrase_order_matters(idx, tok):
    # "fox brown" (reversed) appears nowhere.
    assert _eval('"fox brown"', idx, tok) == set()


def test_phrase_three_terms(idx, tok):
    # "brown fox jumps": only d2 has fox jumps adjacent.
    assert _eval('"brown fox jumps"', idx, tok) == {2}


def test_phrase_single_term_is_term(idx, tok):
    assert _eval('"brown"', idx, tok) == {0, 1, 2, 3}


def test_phrase_with_stemming():
    # With stemming, "running fox" should match "running foxes".
    cfg = IndexConfig(use_stopwords=False, use_stemming=True)
    idx2 = InvertedIndex.build(
        documents_from_texts(["the running foxes are fast"]), cfg
    )
    tok2 = Tokenizer(cfg)
    assert parse_query('"running fox"', tok2).evaluate(idx2) == {0}


# ---- error handling ------------------------------------------------------

def test_unterminated_phrase(idx, tok):
    with pytest.raises(QueryParseError):
        parse_query('"brown fox', tok)


def test_missing_paren(idx, tok):
    with pytest.raises(QueryParseError):
        parse_query("(brown OR dog", tok)


def test_empty_query_is_empty_node(idx, tok):
    assert parse_query("", tok).evaluate(idx) == set()


# ---- engine auto-mode (boolean results are BM25-ranked) ------------------

def test_engine_boolean_results_ranked():
    engine = SearchEngine.index_texts(CORPUS, config=RAW)
    results = engine.search("quick AND fox")
    ids = [r.doc_id for r in results]
    assert set(ids) == {0, 2}
    # d0 (short) should outrank d2 (long) -> ranked, not arbitrary.
    assert ids == [0, 2]
    assert results[0].score > results[1].score


def test_engine_phrase_search():
    engine = SearchEngine.index_texts(CORPUS, config=RAW)
    ids = {r.doc_id for r in engine.search('"brown fox"')}
    assert ids == {0, 2}


def test_engine_not_query_returns_docs():
    engine = SearchEngine.index_texts(CORPUS, config=RAW)
    ids = {r.doc_id for r in engine.search("NOT fox")}
    assert ids == {1, 3}


def test_engine_plain_text_is_ranked():
    engine = SearchEngine.index_texts(CORPUS, config=RAW)
    ids = [r.doc_id for r in engine.search("quick brown")]
    assert ids == [3, 0, 2, 1]
