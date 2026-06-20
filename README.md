# searchio

A from-scratch full-text search engine in **pure Python**, with **zero runtime
dependencies** (standard library only). It tokenizes documents, builds an
inverted index, and ranks results with **BM25** — the same ranking function used
by Lucene and Elasticsearch. It supports plain ranked search, boolean queries
(`AND` / `OR` / `NOT` with grouping), and `"phrase queries"`, plus on-disk
persistence and a CLI.

Everything is implemented from scratch, including a hand-rolled Porter stemmer,
so there is nothing to install but Python itself.

---

## Features

- **Tokenizer** — Unicode-aware, lowercasing, stopword filtering, optional
  Porter stemming, apostrophe-clitic stripping (`don't` → `dont`).
- **Inverted index** — `term → {doc_id → (term_frequency, positions)}`, plus
  per-document length and corpus statistics.
- **BM25 ranking** — the non-negative Lucene-style IDF; pure, auditable, and
  unit-tested against exact hand-computed scores.
- **Query language** — free text (ranked), boolean `AND`/`OR`/`NOT`, grouping
  with `()`, and `"phrase queries"` (positional, order-sensitive).
- **Persistence** — save/load the whole index as gzip-compressed JSON; reopen
  without re-indexing. The tokenizer config travels with the index so query-time
  tokenization always matches index-time tokenization.
- **CLI** — `searchio index <folder>` and `searchio query "<terms>"`.
- **Tested** — 163 tests assert exact BM25 scores, ranking order, boolean/phrase
  correctness, stemmer reference pairs, and persistence round-trips.

---

## Install

No dependencies are required to use the library or CLI:

```bash
git clone https://github.com/Vansh4195/searchio.git
cd searchio
pip install -e .            # installs the `searchio` console command
```

Or just run it in place with `PYTHONPATH=.` (no install needed).

To run the test suite:

```bash
pip install -r requirements.txt   # pytest, dev-only
pytest -q
```

`searchio` runs on Python 3.9+ (tested on 3.9, 3.13, and 3.14).

---

## Quick start (library)

```python
from searchio import SearchEngine

engine = SearchEngine.index_texts([
    "the quick brown fox",
    "the lazy brown dog",
    "the quick brown fox jumps over the lazy dog",
    "quick brown foxes are quick",
])

# Plain ranked search (BM25)
for r in engine.search("quick brown"):
    print(r.doc_id, round(r.score, 4), r.title)

# Boolean query
engine.search("brown AND NOT dog")        # docs with "brown" but not "dog"

# Phrase query (positional, order-sensitive)
engine.search('"brown fox"')

# Persist and reopen later — no re-indexing
engine.save(".searchio")
engine2 = SearchEngine.open(".searchio")
```

Index a folder of `.txt` / `.md` files instead:

```python
engine = SearchEngine.index_folder("examples/corpus")
```

---

## Quick start (CLI)

```bash
# Build and persist an index
searchio index examples/corpus --index-dir .searchio

# Query it
searchio query "search engine bm25" --index-dir .searchio
searchio query "dog AND NOT fox"    --index-dir .searchio
searchio query '"brown fox"'        --index-dir .searchio --json
```

Example output:

```
 1. [ 2.6594] How Search Engines Work
       examples/corpus/search_engines.txt
       How Search Engines Work A search engine builds an inverted index ...
```

CLI exit codes: `0` success, `2` usage error, `3` no index / version mismatch /
query parse error.

Run the full guided demo:

```bash
python examples/demo.py
```

---

## How ranking works (BM25)

For a query term *t* and document *d*, with `N` documents, document frequency
`df`, term frequency `f(t,d)`, document length `|d|`, and average document length
`avgdl`:

```
idf(t)   = ln( 1 + (N - df + 0.5) / (df + 0.5) )

score(d) = Σ_t  idf(t) · ( f(t,d) · (k1 + 1) )
                          ───────────────────────────────────────
                          ( f(t,d) + k1 · (1 - b + b · |d| / avgdl) )
```

Defaults: `k1 = 1.5`, `b = 0.75`. This IDF form is always ≥ 0 (matching
Lucene/Elasticsearch). Higher `b` increases length normalization; `k1` controls
term-frequency saturation.

### Worked example

Corpus (stemming off, stopwords off):

| id | text                                            | length |
|----|-------------------------------------------------|--------|
| d0 | the quick brown fox                             | 4      |
| d1 | the lazy brown dog                              | 4      |
| d2 | the quick brown fox jumps over the lazy dog     | 9      |
| d3 | quick brown foxes are quick                     | 5      |

So `N = 4` and `avgdl = 22 / 4 = 5.5`. For the query `brown fox` on **d0**:

- `brown`: `df = 4`, `tf = 1` → `idf = ln(1 + 0.5/4.5) ≈ 0.10536`
- `fox`:   `df = 2`, `tf = 1` → `idf = ln(2) ≈ 0.69315`

Plugging into the formula gives `score(d0) ≈ 0.9102`. The ranking for `brown fox`
across the corpus is `[d0, d2, d1, d3]` — the short doc containing both terms
ranks first, the long doc containing both terms second, and the brown-only docs
last. These exact values are asserted in `tests/test_bm25.py` and
`tests/test_ranking.py`.

Retrieval uses **term-at-a-time accumulation** over the posting lists only (it
never scans the whole corpus) with a top-k heap and a deterministic tie-break by
ascending doc id.

---

## Architecture

```
searchio/
├── config.py      # IndexConfig (persisted with the index)
├── stopwords.py   # English stopword set
├── stemmer.py     # hand-rolled Porter stemmer (no deps)
├── tokenizer.py   # text -> tokens (lowercase, filter, stem, positions)
├── corpus.py      # Document, load_folder()
├── index.py       # InvertedIndex: postings, doc stats, build
├── bm25.py        # pure BM25 scorer + ranked search
├── query.py       # recursive-descent parser + AST (bool/phrase) eval
├── store.py       # gzip-JSON save_index / load_index
├── engine.py      # SearchEngine facade (auto plain vs boolean/phrase)
└── cli.py         # argparse CLI (index / query)
```

Dependency direction (no cycles):
`stopwords`, `stemmer` → `tokenizer` → `index` → `bm25` / `query` → `engine` →
`cli`; `corpus` and `store` are leaves.

A key design choice: the **`IndexConfig` is persisted alongside the index**, so
the tokenizer used at query time is guaranteed to match the one used at index
time — eliminating the most common real-world search bug (tokenizer skew).

---

## Public API

| Object | Purpose |
|--------|---------|
| `SearchEngine` | Build / open / save an index and run queries. |
| `SearchResult` | A ranked hit: `doc_id`, `score`, `path`, `title`, `snippet`. |
| `InvertedIndex` | The inverted index data structure and stats. |
| `BM25` | Pure BM25 scorer (`idf`, `term_score`, `score`, `search`). |
| `Tokenizer` / `Token` | The tokenization pipeline. |
| `IndexConfig` | Tokenizer / index configuration. |
| `parse_query` | Parse a query string into an evaluable AST. |

---

## Design notes & non-goals

The v1 engine deliberately omits distributed/sharded indexes, incremental
segment merging, concurrency, a network server, and fuzzy/typo search. The code
leaves clean extension points for these: segment-based incremental indexing,
positional compression (delta + varint), field boosting / BM25F, a persisted IDF
cache, and a `--server` mode wrapping `SearchEngine` in `http.server`.

---

## License

MIT © Vansh Singh
