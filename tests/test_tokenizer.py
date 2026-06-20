"""Tokenizer tests: lowercasing, stopwords, min length, positions, clitics."""

from __future__ import annotations

from searchio.config import IndexConfig
from searchio.tokenizer import Token, Tokenizer


def test_lowercasing_and_positions():
    tok = Tokenizer(IndexConfig(use_stopwords=False, use_stemming=False))
    tokens = tok.tokenize("The Quick Brown FOX")
    assert tokens == [
        Token("the", 0),
        Token("quick", 1),
        Token("brown", 2),
        Token("fox", 3),
    ]


def test_stopwords_removed_before_stemming():
    tok = Tokenizer(IndexConfig(use_stopwords=True, use_stemming=False))
    terms = tok.terms("the quick brown fox over the lazy dog")
    # "the" and "over" are stopwords -> dropped.
    assert terms == ["quick", "brown", "fox", "lazy", "dog"]


def test_positions_are_on_filtered_stream():
    tok = Tokenizer(IndexConfig(use_stopwords=True, use_stemming=False))
    tokens = tok.tokenize("the quick the brown")
    # Stopword 'the' dropped; surviving tokens get sequential positions 0,1.
    assert tokens == [Token("quick", 0), Token("brown", 1)]


def test_min_token_len():
    tok = Tokenizer(IndexConfig(use_stopwords=False, use_stemming=False,
                                min_token_len=3))
    terms = tok.terms("a an ant anteater")
    # "a"(1), "an"(2) dropped; "ant"(3), "anteater"(8) kept.
    assert terms == ["ant", "anteater"]


def test_apostrophe_clitic_stripped():
    tok = Tokenizer(IndexConfig(use_stopwords=False, use_stemming=False))
    terms = tok.terms("don't can't it's")
    assert terms == ["dont", "cant", "its"]


def test_unicode_word_chars_kept():
    tok = Tokenizer(IndexConfig(use_stopwords=False, use_stemming=False))
    terms = tok.terms("café naïve résumé")
    assert terms == ["café", "naïve", "résumé"]


def test_numbers_and_alphanumerics_kept():
    tok = Tokenizer(IndexConfig(use_stopwords=False, use_stemming=False))
    terms = tok.terms("bm25 ranks 100 documents")
    assert terms == ["bm25", "ranks", "100", "documents"]


def test_punctuation_splits_tokens():
    tok = Tokenizer(IndexConfig(use_stopwords=False, use_stemming=False))
    terms = tok.terms("hello, world! search-engine")
    assert terms == ["hello", "world", "search", "engine"]


def test_stemming_applied_when_enabled():
    tok = Tokenizer(IndexConfig(use_stopwords=False, use_stemming=True))
    # "running" -> "run", "foxes" -> "fox"
    terms = tok.terms("running foxes quickly")
    assert "run" in terms
    assert "fox" in terms


def test_empty_text():
    tok = Tokenizer()
    assert tok.tokenize("") == []
    assert tok.tokenize("   \n\t  ") == []
