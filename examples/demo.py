#!/usr/bin/env python3
"""End-to-end demo of searchio.

Run from the repo root:

    python examples/demo.py

It builds an index over the example corpus, runs several kinds of query
(plain ranked, boolean, phrase), and demonstrates a save/load round-trip.

Author: Vansh Singh
"""

from __future__ import annotations

import os
import sys
import tempfile

# Make the package importable when run directly from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from searchio import SearchEngine  # noqa: E402


def banner(title: str) -> None:
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def show(engine: SearchEngine, query: str, top_k: int = 5) -> None:
    print(f"\nquery: {query!r}")
    results = engine.search(query, top_k=top_k)
    if not results:
        print("  (no results)")
        return
    for i, r in enumerate(results, start=1):
        print(f"  {i}. [{r.score:6.4f}] {r.title}  ({r.path})")


def main() -> int:
    corpus_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus")

    banner("1) Index the example corpus")
    engine = SearchEngine.index_folder(corpus_dir)
    idx = engine.index
    print(f"indexed {idx.N} documents, {idx.vocab_size} terms, "
          f"avgdl={idx.avgdl:.2f}")

    banner("2) Plain ranked text search (BM25)")
    show(engine, "search engine ranking")
    show(engine, "lazy brown dog")

    banner("3) Boolean queries (AND / OR / NOT, with grouping)")
    show(engine, "dog AND NOT fox")
    show(engine, "fox OR python")
    show(engine, "search AND (python OR bm25)")

    banner("4) Phrase queries")
    show(engine, '"brown fox"')
    show(engine, '"inverted index"')

    banner("5) Persist to disk, reopen, and re-query")
    with tempfile.TemporaryDirectory() as tmp:
        engine.save(tmp)
        reopened = SearchEngine.open(tmp)
        before = [(r.doc_id, round(r.score, 6)) for r in engine.search("bm25 ranking")]
        after = [(r.doc_id, round(r.score, 6)) for r in reopened.search("bm25 ranking")]
        print(f"results before save: {before}")
        print(f"results after load : {after}")
        print("identical:", before == after)

    print("\nDemo complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
