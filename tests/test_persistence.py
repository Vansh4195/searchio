"""Persistence tests: save/load round-trip equality and identical results.

Also validates the JSON payload against the stdlib json module directly
(decompress the gzip, json.loads, compare) to prove the format is plain,
inspectable JSON -- not an opaque blob.

Author: Vansh Singh
"""

from __future__ import annotations

import gzip
import json
import os

import pytest

from searchio.bm25 import BM25
from searchio.config import IndexConfig
from searchio.corpus import documents_from_texts
from searchio.engine import SearchEngine
from searchio.index import InvertedIndex
from searchio.store import (
    IndexVersionError,
    load_index,
    read_manifest,
    save_index,
)

CORPUS = [
    "the quick brown fox",
    "the lazy brown dog",
    "the quick brown fox jumps over the lazy dog",
    "quick brown foxes are quick",
]


def _build(config):
    return InvertedIndex.build(documents_from_texts(CORPUS), config)


def test_round_trip_equality(tmp_path):
    cfg = IndexConfig(use_stopwords=False, use_stemming=False)
    idx = _build(cfg)
    save_index(idx, str(tmp_path))
    loaded = load_index(str(tmp_path))

    assert loaded.N == idx.N
    assert loaded.total_len == idx.total_len
    assert loaded.avgdl == idx.avgdl
    assert loaded.doc_len == idx.doc_len
    assert loaded.doc_meta == idx.doc_meta
    assert loaded.config == idx.config
    assert loaded.vocab_size == idx.vocab_size

    # Deep posting equality.
    assert set(loaded.postings) == set(idx.postings)
    for term in idx.postings:
        for doc_id, post in idx.postings[term].items():
            lp = loaded.postings[term][doc_id]
            assert lp.tf == post.tf
            assert lp.positions == post.positions


def test_search_results_identical_after_reload(tmp_path):
    cfg = IndexConfig(use_stopwords=False, use_stemming=False)
    e1 = SearchEngine.index_texts(CORPUS, config=cfg)
    e1.save(str(tmp_path))
    e2 = SearchEngine.open(str(tmp_path))

    for q in ["quick brown", "brown fox", "quick AND fox", '"brown fox"', "NOT fox"]:
        r1 = [(r.doc_id, round(r.score, 9)) for r in e1.search(q)]
        r2 = [(r.doc_id, round(r.score, 9)) for r in e2.search(q)]
        assert r1 == r2, f"mismatch for query {q!r}"


def test_payload_is_plain_json_via_stdlib(tmp_path):
    cfg = IndexConfig(use_stopwords=False, use_stemming=False)
    idx = _build(cfg)
    save_index(idx, str(tmp_path))

    # Read the gzip ourselves and parse with the stdlib json module.
    with gzip.open(os.path.join(str(tmp_path), "index.json.gz"), "rb") as fh:
        data = json.loads(fh.read().decode("utf-8"))

    assert data["N"] == 4
    assert data["schema_version"] == 1
    assert data["total_len"] == 22
    # postings keys are strings (JSON), doc ids are stringified.
    assert "brown" in data["postings"]
    assert set(data["postings"]["brown"].keys()) == {"0", "1", "2", "3"}
    # Each posting is [tf, [positions...]].
    tf, positions = data["postings"]["the"]["2"]
    assert tf == 2
    assert positions == [0, 6]


def test_manifest_written(tmp_path):
    cfg = IndexConfig(use_stopwords=False, use_stemming=False)
    save_index(_build(cfg), str(tmp_path))
    manifest = read_manifest(str(tmp_path))
    assert manifest["N"] == 4
    assert manifest["schema_version"] == 1
    assert manifest["vocab_size"] == 10
    assert "built_at" in manifest


def test_config_preserved_so_query_tokenization_matches(tmp_path):
    # Build with stemming ON, persist, reopen -> a "foxes" query must still
    # stem to "fox" and hit the right docs.
    cfg = IndexConfig(use_stopwords=True, use_stemming=True)
    e1 = SearchEngine.index_texts(CORPUS, config=cfg)
    e1.save(str(tmp_path))
    e2 = SearchEngine.open(str(tmp_path))
    assert e2.index.config.use_stemming is True
    ids = {r.doc_id for r in e2.search("foxes")}
    # "foxes" -> "fox" matches d0, d2, d3.
    assert ids == {0, 2, 3}


def test_missing_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_index(str(tmp_path / "nope"))


def test_version_mismatch_raises(tmp_path):
    cfg = IndexConfig(use_stopwords=False, use_stemming=False)
    save_index(_build(cfg), str(tmp_path))
    # Corrupt the schema version on disk.
    path = os.path.join(str(tmp_path), "index.json.gz")
    with gzip.open(path, "rb") as fh:
        data = json.loads(fh.read().decode("utf-8"))
    data["schema_version"] = 999
    with gzip.open(path, "wb") as fh:
        fh.write(json.dumps(data).encode("utf-8"))
    with pytest.raises(IndexVersionError):
        load_index(str(tmp_path))
