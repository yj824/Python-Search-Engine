"""Rank saved web pages against a query using a local inverted index."""

import argparse
import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from nltk.stem import PorterStemmer

from indexer import tokenize, tokenize_and_stem

LOW_VALUE_URL_HINTS = {
    "site-map", "sitemap", "tag", "tags", "archive", "category", "categories"
}

LOW_VALUE_TITLE_HINTS = {
    "site map", "sitemap", "tag", "tags", "archive", "category", "categories"
}


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def hamming_distance(x: int, y: int) -> int:
    return (x ^ y).bit_count()


def tf_weight(tf: int) -> float:
    if tf <= 0:
        return 0.0
    return 1.0 + math.log10(tf)


def compute_idf(num_docs: int, df: int) -> float:
    if df <= 0 or num_docs <= 0:
        return 0.0
    return 1.0 + math.log10((num_docs + 1) / (df + 1))


def build_postings_dict(postings_raw):
    postings = {}
    for term_id, plist in postings_raw.items():
        pdict = {doc_id: tf for doc_id, tf in plist}
        postings[term_id] = {
            "dict": pdict,
            "df": len(plist)
        }
    return postings


def precompute_doc_norms(postings, num_docs: int):
    doc_norm_sq = defaultdict(float)

    for term_id, entry in postings.items():
        df = entry["df"]
        idf = compute_idf(num_docs, df)
        if idf == 0:
            continue

        for doc_id, tf in entry["dict"].items():
            w_dt = tf_weight(tf) * idf
            doc_norm_sq[doc_id] += w_dt * w_dt

    doc_norms = {}
    for doc_id, sq in doc_norm_sq.items():
        doc_norms[doc_id] = math.sqrt(sq)

    return doc_norms


class SearchEngine:
    def __init__(
        self,
        vocab_path="vocab.pkl",
        postings_path="postings.pkl",
        doc_map_path="doc_map.pkl",
        doc_stats_path="doc_stats.pkl"
    ):
        self.stemmer = PorterStemmer()

        self.term_to_id = load_pickle(vocab_path)
        self.postings = build_postings_dict(load_pickle(postings_path))
        self.doc_map = load_pickle(doc_map_path)
        self.doc_stats = load_pickle(doc_stats_path)

        self.num_docs = len(self.doc_map)
        self.doc_norms = precompute_doc_norms(self.postings, self.num_docs)

    @classmethod
    def from_directory(cls, directory):
        root = Path(directory)
        return cls(*(root / name for name in (
            "vocab.pkl", "postings.pkl", "doc_map.pkl", "doc_stats.pkl"
        )))

    def _get_candidates(self, term_ids, require_all_terms=True):
        # Start with the rarest term to keep intermediate intersections small.
        groups = sorted((self.postings[t]["dict"] for t in term_ids), key=len)
        if not groups:
            return set()
        candidates = set(groups[0])
        for group in groups[1:]:
            if require_all_terms:
                candidates.intersection_update(group)
                if not candidates:
                    break
            else:
                candidates.update(group)
        return candidates

    def _score_tfidf_cosine(self, q_counter, candidate_docs):
        scores = defaultdict(float)

        query_weights = {}
        for term, qtf in q_counter.items():
            term_id = self.term_to_id[term]
            df = self.postings[term_id]["df"]
            idf = compute_idf(self.num_docs, df)
            query_weights[term_id] = tf_weight(qtf) * idf

        query_norm = math.sqrt(sum(w * w for w in query_weights.values()))
        if query_norm == 0:
            return []

        for term_id, w_tq in query_weights.items():
            df = self.postings[term_id]["df"]
            idf = compute_idf(self.num_docs, df)

            for doc_id, tf in self.postings[term_id]["dict"].items():
                if doc_id not in candidate_docs:
                    continue

                w_dt = tf_weight(tf) * idf
                scores[doc_id] += w_dt * w_tq

        ranked = []
        total_query_terms = len(q_counter)

        for doc_id, dot_product in scores.items():
            doc_norm = self.doc_norms.get(doc_id, 0.0)
            if doc_norm == 0:
                continue

            cosine = dot_product / (doc_norm * query_norm)

            matched_terms = 0
            for term in q_counter:
                term_id = self.term_to_id[term]
                if doc_id in self.postings[term_id]["dict"]:
                    matched_terms += 1

            coverage = matched_terms / total_query_terms if total_query_terms > 0 else 0.0
            final_score = cosine * (1.0 + 0.12 * coverage)

            ranked.append((doc_id, final_score))

        return ranked

    def _apply_boosts(self, query, q_counter, ranked_results):
        raw_tokens = tokenize(query)
        query_phrase = " ".join(raw_tokens).lower()
        query_terms = set(q_counter.keys())

        boosted = []

        for doc_id, score in ranked_results:
            stats = self.doc_stats[doc_id]
            url = self.doc_map[doc_id].lower()
            title_text = stats["title_text"]
            new_score = score

            title_overlap = len(query_terms.intersection(stats["title_terms"]))
            url_overlap = len(query_terms.intersection(stats["url_terms"]))

            if len(query_terms) > 0:
                new_score += 0.04 * title_overlap
                new_score += 0.03 * url_overlap

            if query_terms and query_terms.issubset(stats["title_terms"]):
                new_score += 0.12

            if query_phrase and query_phrase in title_text:
                new_score += 0.20

            if query_phrase and query_phrase.replace(" ", "-") in url:
                new_score += 0.18

            boosted.append((doc_id, new_score))

        return boosted

    def _apply_penalties(self, ranked_results):
        penalized = []
        for doc_id, score in ranked_results:
            path_terms = set(urlsplit(self.doc_map[doc_id]).path.lower().split("/"))
            title = self.doc_stats[doc_id]["title_text"]
            if path_terms.intersection(LOW_VALUE_URL_HINTS):
                score -= 0.08
            if title in LOW_VALUE_TITLE_HINTS:
                score -= 0.06
            penalized.append((doc_id, score))
        return sorted(penalized, key=lambda item: (-item[1], item[0]))

    def _remove_exact_duplicates(self, ranked_results):
        seen_hashes = set()
        filtered = []

        for doc_id, score in ranked_results:
            content_hash = self.doc_stats[doc_id]["content_hash"]
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
            filtered.append((doc_id, score))

        return filtered

    def _remove_near_duplicates(self, ranked_results, threshold=3, limit=None):
        filtered = []
        kept_ids = []

        for doc_id, score in ranked_results:
            current_hash = self.doc_stats[doc_id]["simhash"]
            duplicate = False

            for kept_id in kept_ids:
                kept_hash = self.doc_stats[kept_id]["simhash"]
                if hamming_distance(current_hash, kept_hash) <= threshold:
                    duplicate = True
                    break

            if not duplicate:
                filtered.append((doc_id, score))
                kept_ids.append(doc_id)
                if limit is not None and len(filtered) >= limit:
                    break

        return filtered

    def search(self, query: str, top_k=5, require_all_terms=True, simhash_threshold=3):
        query_terms = tokenize_and_stem(query, self.stemmer)
        if not query_terms or top_k <= 0:
            return []

        present_terms = [t for t in query_terms if t in self.term_to_id]
        if not present_terms or (require_all_terms and len(present_terms) != len(query_terms)):
            return []

        q_counter = Counter(present_terms)
        term_ids = [self.term_to_id[t] for t in q_counter.keys()]

        candidate_docs = self._get_candidates(term_ids, require_all_terms=require_all_terms)
        if not candidate_docs:
            return []

        ranked = self._score_tfidf_cosine(q_counter, candidate_docs)
        ranked = self._apply_boosts(query, q_counter, ranked)
        ranked = self._apply_penalties(ranked)
        ranked = self._remove_exact_duplicates(ranked)
        return self._remove_near_duplicates(ranked, threshold=simhash_threshold, limit=top_k)

    def search_urls(self, query: str, top_k=5, require_all_terms=True, simhash_threshold=3):
        results = self.search(
            query=query,
            top_k=top_k,
            require_all_terms=require_all_terms,
            simhash_threshold=simhash_threshold
        )
        return [(self.doc_map[doc_id], score) for doc_id, score in results]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", help="Enter a quoted query or omit for interactive search")
    parser.add_argument("--index", type=Path, default=Path("index"), help="Index directory")
    parser.add_argument("--any", action="store_true", help="Match any query term")
    parser.add_argument("--top", type=int, default=5, help="Maximum results per query")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    try:
        engine = SearchEngine.from_directory(args.index)
    except FileNotFoundError:
        parser.error(f"Index incomplete at {args.index}. Build it with indexer.py first.")

    def display(query):
        results = engine.search_urls(query, top_k=args.top, require_all_terms=not args.any)
        if not results:
            print("No results.")
        for rank, (url, score) in enumerate(results, 1):
            print(f"{rank}. {url}  [score={score:.4f}]")

    if args.query is not None:
        display(args.query)
        return
    while True:
        try:
            query = input("Search (exit to quit)> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if query.lower() == "exit":
            break
        display(query)


if __name__ == "__main__":
    main()
