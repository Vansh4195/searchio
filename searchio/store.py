"""Index persistence: save/load to a gzip-compressed JSON document.

On-disk layout for an index directory ``<indexdir>``:
    <indexdir>/index.json.gz   -- postings, doc_len, doc_meta, config, stats
    <indexdir>/manifest.json   -- schema_version, config, build time, N

JSON keeps the index inspectable and dependency-free; gzip keeps it small.
The :class:`~searchio.config.IndexConfig` is persisted so query-time
tokenization matches index-time tokenization.

Author: Vansh Singh
"""

from __future__ import annotations

import gzip
import json
import os
import time

from .config import SCHEMA_VERSION, IndexConfig
from .index import InvertedIndex, Posting

_INDEX_FILE = "index.json.gz"
_MANIFEST_FILE = "manifest.json"


class IndexVersionError(RuntimeError):
    """Raised when a persisted index has an incompatible schema version."""


def _serialize(index: InvertedIndex) -> dict:
    # Postings: term -> { str(doc_id) -> [tf, [positions...]] }
    # (JSON object keys must be strings; we cast doc_id and restore on load.)
    postings_out: dict[str, dict[str, list]] = {}
    for term, plist in index.postings.items():
        postings_out[term] = {
            str(doc_id): [post.tf, post.positions]
            for doc_id, post in plist.items()
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "config": index.config.to_dict(),
        "N": index.N,
        "total_len": index.total_len,
        "doc_len": {str(k): v for k, v in index.doc_len.items()},
        "doc_meta": {str(k): v for k, v in index.doc_meta.items()},
        "postings": postings_out,
    }


def _deserialize(data: dict) -> InvertedIndex:
    version = data.get("schema_version")
    if version != SCHEMA_VERSION:
        raise IndexVersionError(
            f"Index schema version {version} is incompatible with this build "
            f"(expected {SCHEMA_VERSION}). Please re-index."
        )
    config = IndexConfig.from_dict(data.get("config", {}))
    idx = InvertedIndex(config)
    idx.N = int(data["N"])
    idx.total_len = int(data["total_len"])
    idx.doc_len = {int(k): int(v) for k, v in data["doc_len"].items()}
    idx.doc_meta = {int(k): v for k, v in data["doc_meta"].items()}
    for term, plist in data["postings"].items():
        restored: dict[int, Posting] = {}
        for doc_id_str, (tf, positions) in plist.items():
            restored[int(doc_id_str)] = Posting(tf=int(tf),
                                                positions=list(positions))
        idx.postings[term] = restored
    return idx


def save_index(index: InvertedIndex, index_dir: str) -> None:
    """Persist ``index`` into directory ``index_dir`` (created if needed)."""
    os.makedirs(index_dir, exist_ok=True)
    payload = _serialize(index)

    index_path = os.path.join(index_dir, _INDEX_FILE)
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    with gzip.open(index_path, "wb") as fh:
        fh.write(raw)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "config": index.config.to_dict(),
        "N": index.N,
        "vocab_size": index.vocab_size,
        "avgdl": index.avgdl,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
    }
    with open(os.path.join(index_dir, _MANIFEST_FILE), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)


def load_index(index_dir: str) -> InvertedIndex:
    """Load a persisted index from directory ``index_dir``.

    Raises ``FileNotFoundError`` if no index is present, or
    :class:`IndexVersionError` on a schema mismatch.
    """
    index_path = os.path.join(index_dir, _INDEX_FILE)
    if not os.path.isfile(index_path):
        raise FileNotFoundError(f"No index found in: {index_dir}")
    with gzip.open(index_path, "rb") as fh:
        data = json.loads(fh.read().decode("utf-8"))
    return _deserialize(data)


def read_manifest(index_dir: str) -> dict:
    """Read the manifest sidecar (build metadata) for an index dir."""
    with open(os.path.join(index_dir, _MANIFEST_FILE), "r", encoding="utf-8") as fh:
        return json.load(fh)
