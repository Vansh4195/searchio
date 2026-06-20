"""Index tests: exact postings, tf, positions, doc lengths, df, avgdl."""

from __future__ import annotations

import pytest


def test_corpus_stats(raw_index):
    assert raw_index.N == 4
    assert raw_index.total_len == 22
    assert raw_index.avgdl == pytest.approx(5.5)
    # Distinct terms: the, quick, brown, fox, lazy, dog, jumps, over, foxes, are
    assert raw_index.vocab_size == 10


def test_doc_lengths(raw_index):
    assert raw_index.doc_len == {0: 4, 1: 4, 2: 9, 3: 5}


def test_document_frequencies(raw_index):
    # "brown" appears in all 4 docs.
    assert raw_index.df("brown") == 4
    # "quick" appears in d0, d2, d3.
    assert raw_index.df("quick") == 3
    # "fox" appears in d0, d2 (NOT d3 -- that's "foxes" without stemming).
    assert raw_index.df("fox") == 2
    # "the" appears in d0, d1, d2.
    assert raw_index.df("the") == 3
    # "lazy" appears in d1, d2.
    assert raw_index.df("lazy") == 2
    # absent term
    assert raw_index.df("zebra") == 0


def test_term_frequencies_and_positions(raw_index):
    # d2: "the quick brown fox jumps over the lazy dog"
    #      0    1     2     3   4     5    6   7    8
    the_d2 = raw_index.posting("the", 2)
    assert the_d2.tf == 2
    assert the_d2.positions == [0, 6]

    quick_d2 = raw_index.posting("quick", 2)
    assert quick_d2.tf == 1
    assert quick_d2.positions == [1]

    # d3: "quick brown foxes are quick" -> quick at positions 0 and 4
    quick_d3 = raw_index.posting("quick", 3)
    assert quick_d3.tf == 2
    assert quick_d3.positions == [0, 4]


def test_absent_posting_is_none(raw_index):
    assert raw_index.posting("fox", 1) is None  # d1 has no fox
    assert raw_index.posting("zebra", 0) is None


def test_doc_meta(raw_index):
    meta = raw_index.doc_meta[0]
    assert meta["path"] == "doc://0"
    # Title derived from first non-empty line.
    assert meta["title"] == "the quick brown fox"


def test_full_index_stemming_merges_fox_foxes(full_index):
    # With stemming on, "foxes" -> "fox", so fox appears in d0, d2, d3.
    assert full_index.df("fox") == 3
    # Stopwords removed -> "the" should not be a term.
    assert full_index.df("the") == 0


def test_duplicate_doc_id_rejected(raw_config):
    from searchio.corpus import make_document
    from searchio.index import InvertedIndex

    idx = InvertedIndex(raw_config)
    docs = [make_document(0, "hello world")]
    idx2 = InvertedIndex.build(docs, raw_config)
    # Manually adding the same id again should raise.
    from searchio.tokenizer import Tokenizer
    tok = Tokenizer(raw_config)
    with pytest.raises(ValueError):
        idx2._add_document(make_document(0, "again"), tok.tokenize("again"))
