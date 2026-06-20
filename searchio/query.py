"""Query parsing: AST for boolean + phrase queries, and evaluation.

Grammar (precedence: NOT > AND > OR; implicit space == AND):

    query    := or_expr
    or_expr  := and_expr ( "OR" and_expr )*
    and_expr := not_expr ( ("AND" | <space>) not_expr )*
    not_expr := "NOT" not_expr | atom
    atom     := "(" or_expr ")" | phrase | term
    phrase   := '"' term+ '"'

Evaluation returns a set of matching doc ids. Query terms run through the
SAME tokenizer used at index time, so stemming/stopwords are consistent.

A query is "boolean/phrase" if it contains operators, parentheses or
quotes; otherwise it is plain ranked text. The engine BM25-ranks both.

Author: Vansh Singh
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from .index import InvertedIndex
from .tokenizer import Tokenizer

_OPERATORS = {"AND", "OR", "NOT"}

# Tokenize the raw query string into structural tokens: quotes, parens,
# operators (case-sensitive uppercase keywords) and bare words. The word
# pattern [^\s"()]+ deliberately excludes the structural characters so a
# quote/paren attached to a word (e.g. fox" or dog)) is split off rather
# than swallowed into the word.
_QUERY_LEXER = re.compile(r'"|\(|\)|[^\s"()]+')


# --------------------------------------------------------------------------
# AST nodes
# --------------------------------------------------------------------------

class Node:
    """Base class for query AST nodes."""

    def evaluate(self, index: InvertedIndex) -> set[int]:  # pragma: no cover
        raise NotImplementedError

    def terms(self) -> list[str]:
        """All leaf terms in this subtree (for BM25 scoring of results)."""
        return []


@dataclass
class TermNode(Node):
    term: str

    def evaluate(self, index: InvertedIndex) -> set[int]:
        return set(index.postings.get(self.term, {}).keys())

    def terms(self) -> list[str]:
        return [self.term]


@dataclass
class PhraseNode(Node):
    phrase_terms: List[str]

    def evaluate(self, index: InvertedIndex) -> set[int]:
        return _phrase_docs(index, self.phrase_terms)

    def terms(self) -> list[str]:
        return list(self.phrase_terms)


@dataclass
class AndNode(Node):
    left: Node
    right: Node

    def evaluate(self, index: InvertedIndex) -> set[int]:
        return self.left.evaluate(index) & self.right.evaluate(index)

    def terms(self) -> list[str]:
        return self.left.terms() + self.right.terms()


@dataclass
class OrNode(Node):
    left: Node
    right: Node

    def evaluate(self, index: InvertedIndex) -> set[int]:
        return self.left.evaluate(index) | self.right.evaluate(index)

    def terms(self) -> list[str]:
        return self.left.terms() + self.right.terms()


@dataclass
class NotNode(Node):
    child: Node

    def evaluate(self, index: InvertedIndex) -> set[int]:
        return index.doc_ids() - self.child.evaluate(index)

    def terms(self) -> list[str]:
        # NOT terms do not contribute to relevance scoring.
        return []


@dataclass
class EmptyNode(Node):
    """Matches nothing (e.g. an all-stopword query)."""

    def evaluate(self, index: InvertedIndex) -> set[int]:
        return set()


# --------------------------------------------------------------------------
# Phrase matching
# --------------------------------------------------------------------------

def _phrase_docs(index: InvertedIndex, terms: list[str]) -> set[int]:
    """Docs where ``terms`` occur at consecutive positions, in order."""
    if not terms:
        return set()
    if len(terms) == 1:
        return set(index.postings.get(terms[0], {}).keys())

    plists = [index.postings.get(t) for t in terms]
    if any(p is None for p in plists):
        return set()

    candidates = set(plists[0].keys())
    for p in plists[1:]:
        candidates &= set(p.keys())
    if not candidates:
        return set()

    hits: set[int] = set()
    for doc_id in candidates:
        # Precompute position sets for fast membership.
        pos_sets = [set(plists[i][doc_id].positions) for i in range(len(terms))]
        first_positions = plists[0][doc_id].positions
        for start in first_positions:
            if all((start + i) in pos_sets[i] for i in range(1, len(terms))):
                hits.add(doc_id)
                break
    return hits


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

class QueryParseError(ValueError):
    """Raised when a query string cannot be parsed."""


@dataclass
class _Lexeme:
    kind: str   # "TERM", "AND", "OR", "NOT", "LPAREN", "RPAREN", "QUOTE"
    text: str = ""


def _lex(raw: str) -> list[_Lexeme]:
    lexemes: list[_Lexeme] = []
    for m in _QUERY_LEXER.finditer(raw):
        tok = m.group(0)
        if tok == '"':
            lexemes.append(_Lexeme("QUOTE"))
        elif tok == "(":
            lexemes.append(_Lexeme("LPAREN"))
        elif tok == ")":
            lexemes.append(_Lexeme("RPAREN"))
        elif tok in _OPERATORS:
            lexemes.append(_Lexeme(tok))
        else:
            # A bare chunk may end with attached parens/quotes; the simple
            # lexer keeps them separate because the regex matched them
            # individually. Bare words become TERM lexemes.
            lexemes.append(_Lexeme("TERM", tok))
    return lexemes


def is_boolean_query(raw: str) -> bool:
    """True if the query uses operators, grouping or phrase quotes."""
    if '"' in raw or "(" in raw or ")" in raw:
        return True
    tokens = raw.split()
    return any(t in _OPERATORS for t in tokens)


class _Parser:
    """Recursive-descent parser producing a query AST."""

    def __init__(self, lexemes: list[_Lexeme], tokenizer: Tokenizer) -> None:
        self.lex = lexemes
        self.pos = 0
        self.tok = tokenizer

    # -- helpers --
    def _peek(self) -> _Lexeme | None:
        return self.lex[self.pos] if self.pos < len(self.lex) else None

    def _advance(self) -> _Lexeme:
        lx = self.lex[self.pos]
        self.pos += 1
        return lx

    # -- grammar --
    def parse(self) -> Node:
        node = self._parse_or()
        if self._peek() is not None:
            raise QueryParseError(
                f"Unexpected trailing input near '{self._peek().text or self._peek().kind}'"
            )
        return node

    def _parse_or(self) -> Node:
        node = self._parse_and()
        while self._peek() and self._peek().kind == "OR":
            self._advance()
            right = self._parse_and()
            node = OrNode(node, right)
        return node

    def _parse_and(self) -> Node:
        node = self._parse_not()
        while True:
            nxt = self._peek()
            if nxt is None:
                break
            if nxt.kind == "AND":
                self._advance()
                right = self._parse_not()
                node = AndNode(node, right)
            elif nxt.kind in ("TERM", "QUOTE", "LPAREN", "NOT"):
                # Implicit AND between adjacent atoms.
                right = self._parse_not()
                node = AndNode(node, right)
            else:
                break
        return node

    def _parse_not(self) -> Node:
        nxt = self._peek()
        if nxt and nxt.kind == "NOT":
            self._advance()
            return NotNode(self._parse_not())
        return self._parse_atom()

    def _parse_atom(self) -> Node:
        nxt = self._peek()
        if nxt is None:
            raise QueryParseError("Unexpected end of query")
        if nxt.kind == "LPAREN":
            self._advance()
            node = self._parse_or()
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN":
                raise QueryParseError("Missing closing parenthesis")
            self._advance()
            return node
        if nxt.kind == "QUOTE":
            return self._parse_phrase()
        if nxt.kind == "TERM":
            self._advance()
            terms = self.tok.terms(nxt.text)
            if not terms:
                # Stopword / filtered-out single term -> matches nothing.
                return EmptyNode()
            if len(terms) == 1:
                return TermNode(terms[0])
            # A single raw chunk produced multiple terms (rare): treat as AND.
            node: Node = TermNode(terms[0])
            for t in terms[1:]:
                node = AndNode(node, TermNode(t))
            return node
        raise QueryParseError(f"Unexpected token: {nxt.kind}")

    def _parse_phrase(self) -> Node:
        self._advance()  # consume opening quote
        raw_words: list[str] = []
        while True:
            nxt = self._peek()
            if nxt is None:
                raise QueryParseError("Unterminated phrase (missing closing quote)")
            if nxt.kind == "QUOTE":
                self._advance()
                break
            # Inside a phrase, operators/parens are literal words.
            self._advance()
            raw_words.append(nxt.text if nxt.text else nxt.kind.lower())
        # Run the whole phrase through the tokenizer for consistent terms.
        phrase_terms = self.tok.terms(" ".join(raw_words))
        if not phrase_terms:
            return EmptyNode()
        if len(phrase_terms) == 1:
            return TermNode(phrase_terms[0])
        return PhraseNode(phrase_terms)


def parse_query(raw: str, tokenizer: Tokenizer) -> Node:
    """Parse a boolean/phrase query string into an AST.

    Raises :class:`QueryParseError` on malformed input.
    """
    lexemes = _lex(raw)
    if not lexemes:
        return EmptyNode()
    return _Parser(lexemes, tokenizer).parse()
