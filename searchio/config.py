"""Index/tokenizer configuration.

``IndexConfig`` is a frozen dataclass that records every tokenization
decision. It is persisted alongside the index so that query-time
tokenization always matches index-time tokenization -- eliminating the
single most common real-world search bug (tokenizer skew).

Author: Vansh Singh
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

#: Bump when the on-disk format or tokenization semantics change in a way
#: that invalidates previously-built indexes.
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class IndexConfig:
    """Tokenizer + index settings.

    Attributes:
        lowercase: Fold all tokens to lowercase.
        use_stopwords: Drop English stopwords (before stemming).
        use_stemming: Apply the Porter stemmer to surviving tokens.
        min_token_len: Drop tokens shorter than this length.
        schema_version: On-disk schema version (set automatically).
    """

    lowercase: bool = True
    use_stopwords: bool = True
    use_stemming: bool = True
    min_token_len: int = 1
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "IndexConfig":
        # Only keep keys the dataclass knows about (forward-compatible reads).
        fields = {
            "lowercase",
            "use_stopwords",
            "use_stemming",
            "min_token_len",
            "schema_version",
        }
        return cls(**{k: v for k, v in data.items() if k in fields})
