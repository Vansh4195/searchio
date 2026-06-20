"""searchio -- a from-scratch full-text search engine in pure Python.

Public API:
    SearchEngine   -- index folders/texts, persist, and query (BM25-ranked).
    SearchResult   -- a single ranked hit.
    InvertedIndex  -- the inverted index data structure.
    BM25           -- the pure BM25 scorer.
    Tokenizer      -- the tokenization pipeline.
    IndexConfig    -- tokenizer/index configuration.

Example:
    >>> from searchio import SearchEngine
    >>> engine = SearchEngine.index_texts([
    ...     "the quick brown fox",
    ...     "the lazy brown dog",
    ... ])
    >>> [r.doc_id for r in engine.search("brown fox")]
    [0, 1]

Author: Vansh Singh
"""

from __future__ import annotations

from .bm25 import BM25
from .config import IndexConfig
from .corpus import Document, documents_from_texts, load_folder, make_document
from .engine import SearchEngine, SearchResult
from .index import InvertedIndex, Posting
from .query import QueryParseError, parse_query
from .tokenizer import Token, Tokenizer

__version__ = "0.1.0"

__all__ = [
    "BM25",
    "Document",
    "IndexConfig",
    "InvertedIndex",
    "Posting",
    "QueryParseError",
    "SearchEngine",
    "SearchResult",
    "Token",
    "Tokenizer",
    "documents_from_texts",
    "load_folder",
    "make_document",
    "parse_query",
    "__version__",
]
