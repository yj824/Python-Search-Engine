# Python Search Engine

Search a local collection of HTML pages from the command line. The engine builds an inverted index, ranks matches with TF-IDF cosine similarity, and filters duplicate pages so that mirrors do not crowd out distinct results.

## Try a search

The built-in demo generates five synthetic pages, including a copy of the top result. It runs locally, without a web crawler or a separate dataset.

```console
$ python indexer.py --demo
Indexed 5 pages | 36 terms | 0 skipped
$ python search.py "data quality"
1. https://example.org/data-quality  [score=1.3371]
2. https://example.org/pipelines  [score=0.3290]
```

Three pages contain both terms. The guide ranks first because its title, heading and URL all match. The mirror has the same text, so the engine keeps just the higher-ranked copy. The second result discusses quality in the body of a page about pipelines.

## Setup

Use Python 3.10 or later. From the repository directory, create a virtual environment and install the dependencies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python indexer.py --demo
python search.py "data quality"
```

On Windows, use `py -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. Porter stemming requires no additional NLTK downloads.

| Command | Behavior |
| --- | --- |
| `python search.py` | Start an interactive session. Type `exit` to quit. |
| `python search.py "revenue churn"` | Require every term. No demo page contains both. |
| `python search.py --any "revenue churn"` | Return pages containing either term. |
| `python search.py --top 1 "data quality"` | Show only the highest-ranked result. |

## Index your own pages

Save each page as a separate UTF-8 JSON file under a directory such as `pages/`. Nested directories are supported. Each file needs two string fields.

```json
{
  "url": "https://example.org/retention",
  "content": "<title>Customer retention</title><p>Compare churn across signup cohorts.</p>"
}
```

```sh
python indexer.py pages --output my-index
python search.py --index my-index "customer retention"
```

The indexer skips malformed records, blank pages and repeated URLs after removing fragments and trailing slashes. An empty input fails before any index files are written. A successful rebuild replaces the four generated files in the selected directory. Load only trusted indexes because they use Python pickle.

## How ranking works

1. **Extract terms.** Beautiful Soup and lxml parse each page. The indexer tokenizes English text and URLs, applies Porter stemming, and gives extra weight to titles, headings and bold text.
2. **Find candidates.** The default search intersects posting lists starting with the rarest term. An unknown term or empty intersection returns no results. The `--any` option takes the union of available matches.
3. **Rank matches.** Log-scaled term frequencies and smoothed inverse document frequencies form the document and query vectors. The engine adjusts cosine similarity for term coverage, title and URL matches, and navigational pages. The resulting ranking scores can exceed one.
4. **Remove duplicates.** An exact text hash catches copies. A 64-bit SimHash then suppresses pages within three bits of a higher-ranked result. Filtering stops once the requested number of distinct results is reached.

The index is held in memory. The tokenizer handles ASCII letters and digits, and the stemmer is designed for English. Short pages may need a different SimHash threshold.

## Tests

```sh
python -m unittest -v
```

The tests build a temporary index and check ranking, strict and partial matching, duplicate filtering, stemming, input validation and preservation of an existing index when the input is empty.
