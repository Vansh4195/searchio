"""Command-line interface for searchio.

Subcommands:
    searchio index <folder> [--index-dir DIR] [--no-stem] [--no-stopwords]
                            [--min-token-len N]
    searchio query "<query>" [--index-dir DIR] [--top-k N]
                             [--k1 F] [--b F] [--json]

Exit codes:
    0  success
    2  usage error (argparse default)
    3  no index found / version mismatch / query parse error

Author: Vansh Singh
"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .bm25 import BM25
from .config import IndexConfig
from .engine import SearchEngine
from .query import QueryParseError
from .store import IndexVersionError, read_manifest

_DEFAULT_INDEX_DIR = ".searchio"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="searchio",
        description="A from-scratch full-text search engine (BM25).",
    )
    parser.add_argument("--version", action="version",
                        version=f"searchio {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # index
    p_index = sub.add_parser("index", help="Index a folder of text documents.")
    p_index.add_argument("folder", help="Folder containing .txt/.md files.")
    p_index.add_argument("--index-dir", default=_DEFAULT_INDEX_DIR,
                         help=f"Where to write the index (default: {_DEFAULT_INDEX_DIR}).")
    p_index.add_argument("--no-stem", action="store_true",
                         help="Disable Porter stemming.")
    p_index.add_argument("--no-stopwords", action="store_true",
                         help="Disable stopword removal.")
    p_index.add_argument("--min-token-len", type=int, default=1,
                         help="Drop tokens shorter than this (default: 1).")

    # query
    p_query = sub.add_parser("query", help="Query a persisted index.")
    p_query.add_argument("query", help="Query string (plain text, boolean, or \"phrase\").")
    p_query.add_argument("--index-dir", default=_DEFAULT_INDEX_DIR,
                         help=f"Index directory (default: {_DEFAULT_INDEX_DIR}).")
    p_query.add_argument("--top-k", type=int, default=10,
                         help="Number of results to return (default: 10).")
    p_query.add_argument("--k1", type=float, default=1.5, help="BM25 k1 (default: 1.5).")
    p_query.add_argument("--b", type=float, default=0.75, help="BM25 b (default: 0.75).")
    p_query.add_argument("--json", action="store_true",
                         help="Emit results as JSON.")
    return parser


def _cmd_index(args: argparse.Namespace) -> int:
    config = IndexConfig(
        use_stemming=not args.no_stem,
        use_stopwords=not args.no_stopwords,
        min_token_len=args.min_token_len,
    )
    try:
        engine = SearchEngine.index_folder(args.folder, config=config)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    engine.save(args.index_dir)
    idx = engine.index
    print(f"Indexed {idx.N} document(s) -> {args.index_dir}")
    print(f"  vocabulary : {idx.vocab_size} term(s)")
    print(f"  avg length : {idx.avgdl:.2f} tokens")
    print(f"  stemming   : {'on' if config.use_stemming else 'off'}")
    print(f"  stopwords  : {'on' if config.use_stopwords else 'off'}")
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    try:
        engine = SearchEngine.open(args.index_dir, bm25=BM25(k1=args.k1, b=args.b))
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("Hint: run 'searchio index <folder>' first.", file=sys.stderr)
        return 3
    except IndexVersionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    try:
        results = engine.search(args.query, top_k=args.top_k)
    except QueryParseError as exc:
        print(f"error: invalid query: {exc}", file=sys.stderr)
        return 3

    if args.json:
        payload = [
            {
                "rank": i + 1,
                "doc_id": r.doc_id,
                "score": round(r.score, 6),
                "title": r.title,
                "path": r.path,
                "snippet": r.snippet,
            }
            for i, r in enumerate(results)
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if not results:
        print("No results.")
        return 0

    try:
        manifest = read_manifest(args.index_dir)
        print(f"Searching {manifest.get('N', '?')} document(s) for: {args.query!r}\n")
    except Exception:
        print(f"Results for: {args.query!r}\n")

    for i, r in enumerate(results, start=1):
        print(f"{i:>2}. [{r.score:7.4f}] {r.title}")
        print(f"      {r.path}")
        if r.snippet:
            print(f"      {r.snippet}")
        print()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "index":
        return _cmd_index(args)
    if args.command == "query":
        return _cmd_query(args)
    parser.error("unknown command")  # pragma: no cover
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
