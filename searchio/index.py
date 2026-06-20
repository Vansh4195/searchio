"""Inverted index: postings, per-doc stats, and corpus statistics.

Layout (in memory):
    postings:  term -> {doc_id -> Posting}
    doc_len:   doc_id -> number of surviving tokens
    doc_meta:  doc_id -> {"path": ..., "title": ...}
    N:         number of documents
    total_len: sum of doc_len  (avgdl = total_len / N)

These are exactly the quantities BM25 needs, all O(1)/cheap to read.

Author: Vansh Singh
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

from .config import IndexConfig
from .corpus import Document
from .tokenizer import Token, Tokenizer


#: Words of context stored as a preview snippet per document.
_SNIPPET_WORDS = 24


def _make_snippet(text: str) -> str:
    """First ``_SNIPPET_WORDS`` words of ``text`` (for result previews)."""
    words = text.split()
    snippet = " ".join(words[:_SNIPPET_WORDS])
    if len(words) > _SNIPPET_WORDS:
        snippet += " ..."
    return snippet


@dataclass
class Posting:
    """One term's occurrence record within a single document."""

    tf: int
    positions: list[int] = field(default_factory=list)


class InvertedIndex:
    """An in-memory inverted index built from a corpus."""

    def __init__(self, config: IndexConfig | None = None) -> None:
        self.config: IndexConfig = config or IndexConfig()
        self.postings: dict[str, dict[int, Posting]] = defaultdict(dict)
        self.doc_len: dict[int, int] = {}
        self.doc_meta: dict[int, dict] = {}
        self.N: int = 0
        self.total_len: int = 0

    # ---- build -----------------------------------------------------------

    @classmethod
    def build(cls, docs: Iterable[Document],
              config: IndexConfig | None = None) -> "InvertedIndex":
        """Build an index from documents using ``config`` tokenization."""
        config = config or IndexConfig()
        tok = Tokenizer(config)
        idx = cls(config)
        for doc in docs:
            idx._add_document(doc, tok.tokenize(doc.text))
        return idx

    def _add_document(self, doc: Document, tokens: list[Token]) -> None:
        if doc.doc_id in self.doc_len:
            raise ValueError(f"Duplicate doc_id: {doc.doc_id}")
        counts: dict[str, list[int]] = defaultdict(list)
        for t in tokens:
            counts[t.term].append(t.position)
        for term, positions in counts.items():
            # positions are appended in scan order -> already sorted.
            self.postings[term][doc.doc_id] = Posting(tf=len(positions),
                                                       positions=positions)
        self.doc_len[doc.doc_id] = len(tokens)
        self.doc_meta[doc.doc_id] = {
            "path": doc.path,
            "title": doc.title,
            "snippet": _make_snippet(doc.text),
        }
        self.total_len += len(tokens)
        self.N += 1

    # ---- stats -----------------------------------------------------------

    def df(self, term: str) -> int:
        """Document frequency: number of docs containing ``term``."""
        return len(self.postings.get(term, {}))

    @property
    def avgdl(self) -> float:
        """Average document length (in tokens)."""
        if self.N == 0:
            return 0.0
        return self.total_len / self.N

    @property
    def vocab_size(self) -> int:
        """Number of distinct terms in the index."""
        return len(self.postings)

    def doc_ids(self) -> set[int]:
        """The set of all indexed doc ids (used by NOT queries)."""
        return set(self.doc_len.keys())

    def posting(self, term: str, doc_id: int) -> Posting | None:
        """Return the posting for ``term`` in ``doc_id`` or ``None``."""
        return self.postings.get(term, {}).get(doc_id)

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"InvertedIndex(N={self.N}, vocab={self.vocab_size}, "
            f"avgdl={self.avgdl:.3f})"
        )
