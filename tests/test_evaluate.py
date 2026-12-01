import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from broker.evaluate import LabelledQuery, evaluate, read_queries


class StubIndex:
    def __init__(self, results):
        self.results = results

    def search(self, query, *, k):
        return [{"id": failure_id} for failure_id in self.results[query][:k]]


class EvaluationTests(unittest.TestCase):
    def test_precision_uses_fixed_cutoffs_and_excludes_no_match_queries(self):
        index = StubIndex({
            "short list": ["b", "unrelated", "a"],
            "partial match": ["other", "c", "ignored", "d", "e"],
            "abstain on answerable": [],
            "irrelevant question": [],
            "unrelated false positive": ["a"],
        })
        queries = [
            LabelledQuery("question-1", "short list", ("a", "b")),
            LabelledQuery("question-2", "partial match", ("c", "d", "e")),
            LabelledQuery("question-3", "abstain on answerable", ("d",)),
            LabelledQuery("question-4", "irrelevant question", ()),
            LabelledQuery("question-5", "unrelated false positive", ()),
        ]

        result = evaluate(index, queries)

        self.assertEqual(result["answerable_queries"], 3)
        self.assertAlmostEqual(result["macro_precision_at_3"], (2 / 3 + 1 / 3) / 3)
        self.assertAlmostEqual(result["macro_precision_at_5"], (2 / 5 + 3 / 5) / 3)
        self.assertEqual(result["no_match"], {
            "queries": 2, "correctly_empty": 1, "incorrectly_nonempty": 1,
        })
        details = {row["qid"]: row for row in result["queries"]}
        self.assertEqual(details["question-1"]["returned_ids"], ["b", "unrelated", "a"])
        self.assertEqual(details["question-3"]["precision_at_3"], 0)
        self.assertTrue(details["question-4"]["no_match_correct"])
        self.assertFalse(details["question-5"]["no_match_correct"])

    def test_no_answerable_queries_gives_null_precision(self):
        index = StubIndex({"irrelevant": []})
        result = evaluate(index, [LabelledQuery("irrelevant-id", "irrelevant", ())])
        self.assertIsNone(result["macro_precision_at_3"])
        self.assertIsNone(result["macro_precision_at_5"])
        self.assertEqual(result["no_match"]["correctly_empty"], 1)

    def test_query_file_detects_malformed_or_duplicate_rows(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "queries.jsonl"
            valid = {"qid": "question", "query": "example?", "expected_ids": []}
            for rows, diagnostic in [
                ([valid, valid], ":2: duplicate qid"),
                ([{"qid": "id", "query": "example?", "expected_ids": "not-a-list"}], ":1: expected_ids"),
                ([{"qid": "id", "query": "example?", "expected_ids": ["same", "same"]}], ":1: expected_ids contains duplicate"),
                ([["not an object"]], ":1: expected a JSON object"),
            ]:
                with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, diagnostic):
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                    read_queries(path)

            path.write_text(json.dumps(valid) + "\n\n", encoding="utf-8")
            self.assertEqual(read_queries(path), [LabelledQuery("question", "example?", ())])


if __name__ == "__main__":
    unittest.main()
