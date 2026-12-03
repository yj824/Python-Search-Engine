"""Build an inverted index from a directory of saved web pages."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import re
import pickle
import hashlib
import warnings
from collections import defaultdict
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from nltk.stem import PorterStemmer

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
URL_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")


def save_pickle(obj, path: str):
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def normalize_url(url: str) -> str:
    if not url:
        return ""
    url = url.split("#", 1)[0]
    if url.endswith("/"):
        url = url[:-1]
    return url


def tokenize(text: str):
    if not text:
        return []
    return TOKEN_RE.findall(text.lower())


def tokenize_and_stem(text: str, stemmer: PorterStemmer):
    if not text:
        return []
    tokens = tokenize(text)
    return [stemmer.stem(t) for t in tokens if t]


def tokenize_url_and_stem(url: str, stemmer: PorterStemmer):
    if not url:
        return []
    parts = URL_SPLIT_RE.split(url.lower())
    return [stemmer.stem(p) for p in parts if p]


def stable_hash_64(text: str) -> int:
    h = hashlib.md5(text.encode("utf-8")).digest()
    return int.from_bytes(h[:8], byteorder="big", signed=False)


def compute_simhash(weighted_tf, bits=64):
    vector = [0] * bits

    for term, weight in weighted_tf.items():
        h = stable_hash_64(term)
        for i in range(bits):
            if (h >> i) & 1:
                vector[i] += weight
            else:
                vector[i] -= weight

    fingerprint = 0
    for i in range(bits):
        if vector[i] > 0:
            fingerprint |= (1 << i)

    return fingerprint


def extract_document_features(html: str, url: str, stemmer: PorterStemmer):
    weighted_tf = defaultdict(int)

    if not html:
        return {
            "weighted_tf": weighted_tf,
            "doc_length": 0,
            "title_terms": [],
            "url_terms": [],
            "title_text": "",
            "content_hash": ""
        }

    soup = BeautifulSoup(html, "lxml")

    title_text = ""
    if soup.title and soup.title.get_text(strip=True):
        title_text = soup.title.get_text(" ", strip=True)
        for term in tokenize_and_stem(title_text, stemmer):
            weighted_tf[term] += 4

    headings = soup.find_all(["h1", "h2", "h3"])
    if headings:
        heading_text = " ".join(
            h.get_text(" ", strip=True) for h in headings if h.get_text(strip=True)
        )
        for term in tokenize_and_stem(heading_text, stemmer):
            weighted_tf[term] += 3

    bolds = soup.find_all(["strong", "b"])
    if bolds:
        bold_text = " ".join(
            b.get_text(" ", strip=True) for b in bolds if b.get_text(strip=True)
        )
        for term in tokenize_and_stem(bold_text, stemmer):
            weighted_tf[term] += 2

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    normal_text = soup.get_text(" ", strip=True)
    normal_terms = tokenize_and_stem(normal_text, stemmer)
    for term in normal_terms:
        weighted_tf[term] += 1

    url_terms = tokenize_url_and_stem(url, stemmer)
    for term in url_terms:
        weighted_tf[term] += 1

    content_hash = hashlib.md5(normal_text.lower().encode("utf-8")).hexdigest()

    return {
        "weighted_tf": weighted_tf,
        "doc_length": len(normal_terms),
        "title_terms": tokenize_and_stem(title_text, stemmer),
        "url_terms": url_terms,
        "title_text": title_text.lower(),
        "content_hash": content_hash
    }


def build_index(base_dir: str):
    stemmer = PorterStemmer()

    term_to_id = {}
    postings = defaultdict(list)
    doc_map = {}
    doc_stats = {}

    next_term_id = 0
    doc_id = 0
    processed = 0
    skipped = 0

    seen_urls = set()

    for root, directories, files in os.walk(base_dir):
        directories.sort()
        for fn in sorted(files):
            if not fn.endswith(".json"):
                continue

            path = os.path.join(root, fn)

            try:
                with open(path, "r", encoding="utf-8") as f:
                    obj = json.load(f)

                if not isinstance(obj, dict) or not isinstance(obj.get("url"), str):
                    skipped += 1
                    continue

                url = normalize_url(obj["url"].strip())
                html = obj.get("content")

                if not url or not isinstance(html, str) or not html.strip():
                    skipped += 1
                    continue

                if url in seen_urls:
                    skipped += 1
                    continue

                features = extract_document_features(html, url, stemmer)
                weighted_tf = features["weighted_tf"]

                if not weighted_tf or not features["doc_length"]:
                    skipped += 1
                    continue

                seen_urls.add(url)
                doc_id += 1
                doc_map[doc_id] = url

                doc_stats[doc_id] = {
                    "doc_length": features["doc_length"],
                    "title_terms": set(features["title_terms"]),
                    "url_terms": set(features["url_terms"]),
                    "title_text": features["title_text"],
                    "content_hash": features["content_hash"],
                    "simhash": compute_simhash(weighted_tf)
                }

                for term, tf in weighted_tf.items():
                    if term not in term_to_id:
                        term_to_id[term] = next_term_id
                        next_term_id += 1

                    term_id = term_to_id[term]
                    postings[term_id].append((doc_id, tf))

                processed += 1

                if processed % 200 == 0:
                    print(f"Processed {processed} docs... unique terms so far: {len(term_to_id)}")

            except (OSError, ValueError) as e:
                skipped += 1
                print(f"Skipped {path}: {e}")

    return term_to_id, dict(postings), doc_map, doc_stats, processed, skipped


def write_demo(directory):
    """Create five synthetic pages, including an exact copy on a second URL."""
    guide = "<title>Data Quality</title><h1>Data quality checks</h1><p>Detect missing values and duplicate records.</p>"
    pages = {
        "data-quality": guide,
        "mirror": guide,
        "pipelines": "<title>Reliable pipelines</title><p>Use data validation to monitor quality before reporting.</p>",
        "forecasts": "<title>Revenue forecasting</title><p>Compare weekly revenue with a rolling forecast.</p>",
        "metrics": "<title>Customer retention</title><p>Measure churn by signup cohort.</p>",
    }
    for slug, html in pages.items():
        page = {"url": f"https://example.org/{slug}", "content": html}
        (Path(directory) / f"{slug}.json").write_text(json.dumps(page), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("directory", nargs="?", type=Path, help="Directory of JSON pages")
    source.add_argument("--demo", action="store_true", help="Use five built-in sample pages")
    parser.add_argument("--output", type=Path, default=Path("index"), help="Index directory")
    args = parser.parse_args()
    if args.demo:
        with TemporaryDirectory() as directory:
            write_demo(directory)
            result = build_index(directory)
    else:
        if not args.directory.is_dir():
            parser.error(f"Input directory does not exist: {args.directory}")
        result = build_index(args.directory)

    vocab, postings, documents, stats, processed, skipped = result
    if not processed:
        parser.error(f"No valid pages found ({skipped} skipped). No index was written.")
    args.output.mkdir(parents=True, exist_ok=True)
    save_pickle(vocab, args.output / "vocab.pkl")
    save_pickle(postings, args.output / "postings.pkl")
    save_pickle(documents, args.output / "doc_map.pkl")
    save_pickle(stats, args.output / "doc_stats.pkl")
    print(f"Indexed {processed} pages | {len(vocab)} terms | {skipped} skipped")


if __name__ == "__main__":
    main()
