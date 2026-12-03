"""End-to-end checks using temporary, local documents."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from indexer import build_index, write_demo
from search import SearchEngine

ROOT = Path(__file__).resolve().parent


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.index = cls.root / "index"
        subprocess.run(
            [sys.executable, str(ROOT / "indexer.py"), "--demo", "--output", str(cls.index)],
            check=True, capture_output=True, text=True,
        )
        cls.engine = SearchEngine.from_directory(cls.index)

    def test_title_match_first_and_mirror_removed(self):
        results = self.engine.search_urls("data quality")
        self.assertEqual([url for url, _ in results], [
            "https://example.org/data-quality", "https://example.org/pipelines"
        ])

    def test_strict_rejects_unknown_term(self):
        self.assertEqual(self.engine.search("data xyzzy"), [])

    def test_strict_requires_shared_document(self):
        self.assertEqual(self.engine.search("revenue churn"), [])

    def test_any_term_and_limit(self):
        results = self.engine.search("revenue churn xyzzy", require_all_terms=False)
        self.assertEqual(len(results), 2)
        self.assertEqual(self.engine.search("data", top_k=1), self.engine.search("data")[:1])

    def test_case_stemming_and_empty_query(self):
        self.assertEqual(self.engine.search("FORECASTS"), self.engine.search("forecasts"))
        for query in ("forecasts", "forecasting"):
            self.assertEqual(self.engine.search_urls(query)[0][0], "https://example.org/forecasts")
        self.assertEqual(self.engine.search("..."), [])

    def test_common_terms_still_return_results(self):
        self.assertTrue(self.engine.search("example"))

    def test_near_duplicates_keep_higher_rank(self):
        engine = SearchEngine.__new__(SearchEngine)
        engine.doc_stats = {1: {"simhash": 0}, 2: {"simhash": 7}, 3: {"simhash": 255}}
        ranked = [(1, 0.9), (2, 0.8), (3, 0.7)]
        self.assertEqual(engine._remove_near_duplicates(ranked), [ranked[0], ranked[2]])

    def test_duplicate_url_and_invalid_input(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_demo(directory)
            for name, obj in [
                ("z-copy", {"url": "https://example.org/metrics/#top", "content": "Copy"}),
                ("empty", {"url": "https://example.org/blank", "content": "  "}),
                ("wrong-type", []),
            ]:
                (directory / f"{name}.json").write_text(json.dumps(obj), encoding="utf-8")
            self.assertEqual(build_index(directory)[-2:], (5, 3))

    def test_empty_input_preserves_index(self):
        empty = self.root / "empty"
        empty.mkdir()
        result = subprocess.run(
            [sys.executable, str(ROOT / "indexer.py"), str(empty), "--output", str(self.index)],
            capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No valid pages", result.stderr)
        self.assertEqual(SearchEngine.from_directory(self.index).num_docs, 5)


if __name__ == "__main__":
    unittest.main()
