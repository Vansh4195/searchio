"""Shared pytest fixtures: the KNOWN fixed corpus used for exact assertions.

The corpus is intentionally tiny and built in-memory so the tests are
hermetic and every BM25 statistic (N, df, tf, doc_len, avgdl) can be
counted by hand.

For the BM25 / index / ranking tests we use stemming OFF and stopwords
OFF, so that token counts equal raw word counts -- which makes the
hand-computed expected scores transparent and auditable.

Author: Vansh Singh
"""

from __future__ import annotations

import pytest

from searchio.config import IndexConfig
from searchio.corpus import documents_from_texts
from searchio.index import InvertedIndex

# The fixed corpus. Token counts (stopwords OFF, stemming OFF):
#   d0: "the quick brown fox"                          -> 4 tokens
#   d1: "the lazy brown dog"                           -> 4 tokens
#   d2: "the quick brown fox jumps over the lazy dog"  -> 9 tokens
#   d3: "quick brown foxes are quick"                  -> 5 tokens
# Total length = 22, N = 4, avgdl = 22 / 4 = 5.5
CORPUS_TEXTS = [
    "the quick brown fox",
    "the lazy brown dog",
    "the quick brown fox jumps over the lazy dog",
    "quick brown foxes are quick",
]

# Raw (no stemming, no stopwords) config -- the analytic test config.
RAW_CONFIG = IndexConfig(
    lowercase=True, use_stopwords=False, use_stemming=False, min_token_len=1
)

# A "realistic" config with stemming + stopwords ON.
FULL_CONFIG = IndexConfig(
    lowercase=True, use_stopwords=True, use_stemming=True, min_token_len=1
)


@pytest.fixture()
def corpus_texts() -> list[str]:
    return list(CORPUS_TEXTS)


@pytest.fixture()
def raw_config() -> IndexConfig:
    return RAW_CONFIG


@pytest.fixture()
def full_config() -> IndexConfig:
    return FULL_CONFIG


@pytest.fixture()
def raw_index() -> InvertedIndex:
    """Index over the fixed corpus with stemming/stopwords OFF."""
    docs = documents_from_texts(CORPUS_TEXTS)
    return InvertedIndex.build(docs, RAW_CONFIG)


@pytest.fixture()
def full_index() -> InvertedIndex:
    """Index over the fixed corpus with stemming/stopwords ON."""
    docs = documents_from_texts(CORPUS_TEXTS)
    return InvertedIndex.build(docs, FULL_CONFIG)
