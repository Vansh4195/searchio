"""Unicode-aware tokenizer with stopword filtering and optional stemming.

Pipeline (per document):
    1. Extract raw word tokens via a Unicode regex.
    2. Lowercase (if configured).
    3. Drop tokens shorter than ``min_token_len``.
    4. Drop stopwords (if configured) -- BEFORE stemming, so the stopword
       set is matched against surface forms.
    5. Stem surviving tokens (if configured).
    6. Assign sequential 0-based positions to the SURVIVING tokens.

Positions are assigned after filtering, so phrase matching is consistent
between index time and query time (both run through this same tokenizer).

Author: Vansh Singh
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import IndexConfig
from .stemmer import stem as porter_stem
from .stopwords import STOPWORDS

# \w+ keeps Unicode word chars; the optional clitic group lets us strip the
# apostrophe from contractions: "don't" -> "dont".
_TOKEN_RE = re.compile(r"\w+(?:'\w+)?", re.UNICODE)


@dataclass(frozen=True)
class Token:
    """A single surviving token and its position in the filtered stream."""

    term: str
    position: int


class Tokenizer:
    """Turns raw text into a list of :class:`Token` objects per the config."""

    def __init__(self, config: IndexConfig | None = None) -> None:
        self.config = config or IndexConfig()

    def _normalize(self, raw: str) -> str | None:
        """Apply lowercasing / clitic stripping / filtering / stemming.

        Returns the final term, or ``None`` if the token is filtered out.
        """
        cfg = self.config
        term = raw
        if cfg.lowercase:
            term = term.lower()
        # Strip an apostrophe clitic: don't -> dont, it's -> its.
        if "'" in term:
            term = term.replace("'", "")
        if len(term) < cfg.min_token_len:
            return None
        if cfg.use_stopwords and term in STOPWORDS:
            return None
        if cfg.use_stemming:
            term = porter_stem(term)
            # Stemming can shrink a token below the floor; re-check.
            if len(term) < cfg.min_token_len:
                return None
        return term

    def tokenize(self, text: str) -> list[Token]:
        """Return the surviving tokens of ``text`` with sequential positions."""
        tokens: list[Token] = []
        pos = 0
        for match in _TOKEN_RE.finditer(text):
            term = self._normalize(match.group(0))
            if term is None:
                continue
            tokens.append(Token(term=term, position=pos))
            pos += 1
        return tokens

    def terms(self, text: str) -> list[str]:
        """Convenience: return just the surviving term strings (in order)."""
        return [t.term for t in self.tokenize(text)]
