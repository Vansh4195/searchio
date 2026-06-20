"""Corpus loading: ``Document`` model and folder loader.

Loads ``.txt`` / ``.md`` files from a folder into dense-id documents.
Pure stdlib.

Author: Vansh Singh
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Iterator

#: File extensions considered text documents.
TEXT_EXTENSIONS = (".txt", ".md", ".markdown", ".text")


@dataclass(frozen=True)
class Document:
    """A single document in the corpus.

    Attributes:
        doc_id: Dense integer id assigned at load time.
        path: Source path (or ``doc://<n>`` for in-memory documents).
        title: First non-empty line, or the filename stem.
        text: Raw document text.
    """

    doc_id: int
    path: str
    title: str
    text: str


def _derive_title(text: str, fallback: str) -> str:
    """Use the first non-empty (stripped) line as the title, else fallback."""
    for line in text.splitlines():
        stripped = line.strip().lstrip("#").strip()  # tolerate markdown headings
        if stripped:
            return stripped
    return fallback


def make_document(doc_id: int, text: str, *, path: str | None = None,
                  title: str | None = None) -> Document:
    """Construct a :class:`Document`, deriving path/title when omitted."""
    resolved_path = path if path is not None else f"doc://{doc_id}"
    resolved_title = title if title is not None else _derive_title(
        text, os.path.basename(resolved_path) or f"doc {doc_id}"
    )
    return Document(doc_id=doc_id, path=resolved_path, title=resolved_title, text=text)


def documents_from_texts(texts: Iterable[str]) -> list[Document]:
    """Build a corpus from in-memory strings (handy for tests/demos)."""
    return [make_document(i, t) for i, t in enumerate(texts)]


def _iter_text_files(folder: str) -> Iterator[str]:
    """Yield text-file paths under ``folder``, sorted for deterministic ids."""
    for root, _dirs, files in os.walk(folder):
        for name in sorted(files):
            if name.lower().endswith(TEXT_EXTENSIONS):
                yield os.path.join(root, name)


def load_folder(folder: str) -> list[Document]:
    """Load all text documents under ``folder`` into a list of Documents.

    Files are visited in sorted path order so doc ids are deterministic.
    Raises ``FileNotFoundError`` if the folder does not exist.
    """
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Corpus folder not found: {folder}")

    docs: list[Document] = []
    doc_id = 0
    for path in sorted(_iter_text_files(folder)):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        stem = os.path.splitext(os.path.basename(path))[0]
        title = _derive_title(text, stem)
        docs.append(Document(doc_id=doc_id, path=path, title=title, text=text))
        doc_id += 1
    return docs
