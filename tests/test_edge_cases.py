"""Adversarial / edge-case regression tests.

These cover boundary conditions found while hardening the engine:

  * ``top_k <= 0`` must consistently mean "no results" on *every* search
    path -- including the pure-NOT (term-less) boolean path, which used to
    silently fall back to ``sorted(matching)[:top_k]`` and return
    "all but the last" doc for a negative ``top_k`` (REGRESSION).
  * Corpora of only-empty documents (avgdl == 0) must not raise.
  * Unicode / special-character terms must survive a save/load round-trip.
  * Phrase matching must be correct for repeated and overlapping terms.
  * The folder loader must exclude non-text files and be deterministic.

Author: Vansh Singh
"""

from __future__ import annotations

import os
import tempfile

import pytest

from searchio.bm25 import BM25
from searchio.config import IndexConfig
from searchio.corpus import documents_from_texts, load_folder
from searchio.engine import SearchEngine
from searchio.index import InvertedIndex
from searchio.query import parse_query
from searchio.tokenizer import Tokenizer

RAW = IndexConfig(use_stopwords=False, use_stemming=False)
CORPUS = [
    "the quick brown fox",
    "the lazy brown dog",
    "the quick brown fox jumps over the lazy dog",
    "quick brown foxes are quick",
]


@pytest.fixture()
def engine():
    return SearchEngine.index_texts(CORPUS, config=RAW)


# ---------------------------------------------------------------------------
# top_k boundary consistency (the fixed bug)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("top_k", [0, -1, -2, -100])
def test_non_positive_top_k_is_empty_on_every_path(engine, top_k):
    # Plain ranked, scored-boolean, and pure-NOT must all agree: no results.
    assert engine.search("brown", top_k=top_k) == []
    assert engine.search("brown AND quick", top_k=top_k) == []
    assert engine.search("NOT fox", top_k=top_k) == []  # <-- the regression


def test_pure_not_negative_top_k_does_not_drop_last_doc(engine):
    # "NOT fox" matches {1, 3}. A negative top_k must NOT return {1}
    # (which is what sorted(matching)[:-1] would have produced).
    assert engine.search("NOT fox", top_k=-1) == []


def test_pure_not_positive_top_k_truncates_by_ascending_id(engine):
    # Term-less results are ordered by ascending doc id.
    ids = [r.doc_id for r in engine.search("NOT fox", top_k=1)]
    assert ids == [1]
    ids_all = sorted(r.doc_id for r in engine.search("NOT fox", top_k=10))
    assert ids_all == [1, 3]


def test_bm25_search_non_positive_top_k_is_empty():
    idx = InvertedIndex.build(documents_from_texts(CORPUS), RAW)
    bm = BM25()
    assert bm.search(idx, ["brown"], top_k=0) == []
    assert bm.search(idx, ["brown"], top_k=-1) == []


# ---------------------------------------------------------------------------
# Degenerate corpora (avgdl == 0 must not raise)
# ---------------------------------------------------------------------------

def test_all_empty_documents_no_division_by_zero():
    # min_token_len huge -> nothing survives -> every doc_len 0 -> avgdl 0.
    cfg = IndexConfig(min_token_len=50)
    idx = InvertedIndex.build(documents_from_texts(["hello world", "foo"]), cfg)
    assert idx.avgdl == 0.0
    assert idx.vocab_size == 0
    bm = BM25()
    assert bm.score(idx, ["hello"], 0) == 0.0
    assert bm.search(idx, ["hello"]) == []


def test_mixed_empty_and_nonempty_documents():
    idx = InvertedIndex.build(
        documents_from_texts(["", "hello world foo"]), RAW
    )
    assert idx.doc_len == {0: 0, 1: 3}
    bm = BM25()
    # Empty doc 0 scores 0 for any term; doc 1 scores positive.
    assert bm.score(idx, ["hello"], 0) == 0.0
    ranked = bm.search(idx, ["hello"])
    assert [d for d, _ in ranked] == [1]


def test_empty_corpus_search_is_empty():
    engine = SearchEngine.index_texts([], config=RAW)
    assert engine.index.N == 0
    assert engine.index.avgdl == 0.0
    assert engine.search("anything") == []


# ---------------------------------------------------------------------------
# Phrase matching with repeated / overlapping terms
# ---------------------------------------------------------------------------

def _phrase(query, docs):
    idx = InvertedIndex.build(documents_from_texts(docs), RAW)
    return sorted(parse_query(query, Tokenizer(RAW)).evaluate(idx))


def test_phrase_repeated_term_runs():
    docs = ["na na na batman", "na batman", "na na batman"]
    assert _phrase('"na na na"', docs) == [0]      # only 3-in-a-row
    assert _phrase('"na na"', docs) == [0, 2]       # any 2-in-a-row


def test_phrase_overlapping_repeats_exact_count():
    docs = ["the the the end"]   # exactly three "the"
    assert _phrase('"the the the"', docs) == [0]
    assert _phrase('"the the the the"', docs) == []  # four would be too many


def test_phrase_order_is_significant():
    docs = ["alpha beta gamma"]
    assert _phrase('"alpha beta"', docs) == [0]
    assert _phrase('"beta alpha"', docs) == []


# ---------------------------------------------------------------------------
# Unicode / special-character persistence round-trip
# ---------------------------------------------------------------------------

def test_unicode_and_special_chars_round_trip(tmp_path):
    docs = [
        "café naïve 日本語 emoji 🚀 test",
        'quote "inside" and back\\slash',
        "tab\there newline",
    ]
    e1 = SearchEngine.index_texts(docs, config=RAW)
    e1.save(str(tmp_path))
    e2 = SearchEngine.open(str(tmp_path))
    assert set(e1.index.postings) == set(e2.index.postings)
    for q in ["café", "日本語", "test", "slash", "tab"]:
        r1 = sorted(r.doc_id for r in e1.search(q))
        r2 = sorted(r.doc_id for r in e2.search(q))
        assert r1 == r2, f"mismatch for {q!r}"


def test_high_position_round_trip(tmp_path):
    big = " ".join(["word"] * 1000 + ["target"])
    e1 = SearchEngine.index_texts([big], config=RAW)
    e1.save(str(tmp_path))
    e2 = SearchEngine.open(str(tmp_path))
    p1 = e1.index.posting("word", 0)
    p2 = e2.index.posting("word", 0)
    assert p1.tf == p2.tf == 1000
    assert p1.positions == p2.positions
    # "word target" phrase still resolves correctly after reload.
    assert {r.doc_id for r in e2.search('"word target"')} == {0}


# ---------------------------------------------------------------------------
# Folder loader robustness
# ---------------------------------------------------------------------------

def test_folder_loader_excludes_non_text_and_is_deterministic(tmp_path):
    (tmp_path / "sub1").mkdir()
    (tmp_path / "sub2").mkdir()
    (tmp_path / "a.txt").write_text("alpha beta", encoding="utf-8")
    (tmp_path / "sub1" / "b.md").write_text("gamma delta", encoding="utf-8")
    (tmp_path / "sub2" / "c.markdown").write_text("epsilon zeta", encoding="utf-8")
    (tmp_path / "ignore.log").write_text("nope", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x00\x01\x02binary")

    docs = load_folder(str(tmp_path))
    assert len(docs) == 3
    # Dense, deterministic, sorted-path ids.
    assert [d.doc_id for d in docs] == [0, 1, 2]
    docs_again = load_folder(str(tmp_path))
    assert [d.path for d in docs] == [d.path for d in docs_again]


def test_folder_loader_handles_invalid_utf8(tmp_path):
    (tmp_path / "weird.txt").write_bytes(b"valid \xff\xfe text \x80 here")
    docs = load_folder(str(tmp_path))
    assert len(docs) == 1
    # errors="replace" -> decoding never raises; text is usable.
    assert "valid" in docs[0].text and "text" in docs[0].text


def test_folder_loader_missing_dir_raises():
    with pytest.raises(FileNotFoundError):
        load_folder("/tmp/searchio_definitely_missing_dir_xyz")


# ---------------------------------------------------------------------------
# Mixed boolean + NOT scoring (surfaces NOT-only matches with score 0)
# ---------------------------------------------------------------------------

def test_or_not_surfaces_not_only_match_with_zero_score():
    # docs: 0=alpha beta, 1=alpha gamma, 2=delta beta, 3=epsilon
    e = SearchEngine.index_texts(
        ["alpha beta", "alpha gamma", "delta beta", "epsilon"], config=RAW
    )
    # (alpha OR NOT beta): {0,1} | {1,3} = {0,1,3}.
    # doc 3 matched only via NOT -> appears with score 0, ranked last.
    results = e.search("alpha OR NOT beta")
    ids = [r.doc_id for r in results]
    assert set(ids) == {0, 1, 3}
    assert ids[-1] == 3
    assert results[-1].score == 0.0
