"""SearchEngine: the public facade tying every component together.

Responsibilities:
    * Build an index from a folder or in-memory texts.
    * Save/open a persisted index.
    * Run a query, auto-detecting plain (ranked) vs boolean/phrase mode,
      and always returning BM25-ranked :class:`SearchResult` objects.
    * Produce a small text snippet around a matched term.

Author: Vansh Singh
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .bm25 import BM25
from .config import IndexConfig
from .corpus import Document, documents_from_texts, load_folder
from .index import InvertedIndex
from .query import is_boolean_query, parse_query
from .store import load_index, save_index
from .tokenizer import Tokenizer

_SNIPPET_WINDOW = 12  # words of context around the first matched term


@dataclass(frozen=True)
class SearchResult:
    """A single ranked search hit."""

    doc_id: int
    score: float
    path: str
    title: str
    snippet: str


class SearchEngine:
    """High-level search engine over an :class:`InvertedIndex`."""

    def __init__(self, index: InvertedIndex, bm25: BM25 | None = None) -> None:
        self.index = index
        self.bm25 = bm25 or BM25()
        self.tokenizer = Tokenizer(index.config)
        # Cache raw document text for snippet generation when available.
        self._doc_text: dict[int, str] = {}

    # ---- construction ----------------------------------------------------

    @classmethod
    def index_folder(cls, folder: str, config: IndexConfig | None = None,
                     bm25: BM25 | None = None) -> "SearchEngine":
        """Build an engine by indexing all text files under ``folder``."""
        docs = load_folder(folder)
        return cls._from_docs(docs, config, bm25)

    @classmethod
    def index_texts(cls, texts: Iterable[str], config: IndexConfig | None = None,
                    bm25: BM25 | None = None) -> "SearchEngine":
        """Build an engine from in-memory text strings (tests/demos)."""
        docs = documents_from_texts(list(texts))
        return cls._from_docs(docs, config, bm25)

    @classmethod
    def index_documents(cls, docs: Iterable[Document],
                        config: IndexConfig | None = None,
                        bm25: BM25 | None = None) -> "SearchEngine":
        """Build an engine from explicit :class:`Document` objects."""
        return cls._from_docs(list(docs), config, bm25)

    @classmethod
    def _from_docs(cls, docs: list[Document], config: IndexConfig | None,
                   bm25: BM25 | None) -> "SearchEngine":
        config = config or IndexConfig()
        index = InvertedIndex.build(docs, config)
        engine = cls(index, bm25)
        engine._doc_text = {d.doc_id: d.text for d in docs}
        return engine

    @classmethod
    def open(cls, index_dir: str, bm25: BM25 | None = None) -> "SearchEngine":
        """Open a persisted index directory."""
        return cls(load_index(index_dir), bm25)

    def save(self, index_dir: str) -> None:
        """Persist the underlying index to ``index_dir``."""
        save_index(self.index, index_dir)

    # ---- search ----------------------------------------------------------

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Run ``query`` and return up to ``top_k`` BM25-ranked results.

        Plain text -> pure BM25 ranked retrieval.
        Operators/quotes -> boolean/phrase filtering, then BM25-ranked.
        """
        query = query.strip()
        if not query:
            return []

        if is_boolean_query(query):
            ranked = self._search_boolean(query, top_k)
        else:
            terms = self.tokenizer.terms(query)
            ranked = self.bm25.search(self.index, terms, top_k=top_k)

        return [self._to_result(doc_id, score) for doc_id, score in ranked]

    def _search_boolean(self, query: str, top_k: int) -> list[tuple[int, float]]:
        ast = parse_query(query, self.tokenizer)
        matching = ast.evaluate(self.index)
        if not matching:
            return []
        scoring_terms = ast.terms()
        if not scoring_terms:
            # Pure NOT (or otherwise term-less) result: rank by ascending id.
            # Guard top_k explicitly: a negative/zero top_k must mean "no
            # results" (matching the heapq.nlargest semantics used on every
            # other search path), NOT "all but the last" -- which is what a
            # bare ``sorted(matching)[:top_k]`` would silently produce for a
            # negative top_k.
            if top_k <= 0:
                return []
            ordered = sorted(matching)[:top_k]
            return [(doc_id, 0.0) for doc_id in ordered]
        return self.bm25.search(self.index, scoring_terms, top_k=top_k,
                                restrict=matching)

    # ---- helpers ---------------------------------------------------------

    def _to_result(self, doc_id: int, score: float) -> SearchResult:
        meta = self.index.doc_meta.get(doc_id, {})
        return SearchResult(
            doc_id=doc_id,
            score=score,
            path=meta.get("path", f"doc://{doc_id}"),
            title=meta.get("title", f"doc {doc_id}"),
            snippet=self._snippet(doc_id),
        )

    def _snippet(self, doc_id: int) -> str:
        """A short preview for the document.

        Prefers a freshly-derived window from cached raw text (in-memory
        engines); otherwise falls back to the snippet persisted in the
        index meta (so opened/loaded indexes still show previews).
        """
        text = self._doc_text.get(doc_id)
        if text:
            words = text.split()
            snippet = " ".join(words[:_SNIPPET_WINDOW])
            if len(words) > _SNIPPET_WINDOW:
                snippet += " ..."
            return snippet
        return self.index.doc_meta.get(doc_id, {}).get("snippet", "")

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"SearchEngine({self.index!r})"
