import json
import tempfile
import unittest
from pathlib import Path

from broker.retrieval import FailureIndex


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "failures.jsonl"

    def index(self, *records, mode="normalized"):
        self.path.write_text(
            "".join(json.dumps({
                "id": failure_id, "team": "test", "log": log, "resolution": resolution,
            }) + "\n" for failure_id, log, resolution in records),
            encoding="utf-8",
        )
        return FailureIndex.from_jsonl(self.path, mode=mode)

    def test_raw_log_preserves_fields_and_unknown_fix(self):
        log = "INFO epoch 19 started\nAllocator reports out of memory."
        index = self.index(
            ("b", "Timeout contacting a vendor.", "Restart the client."),
            ("a", log, "  "),
        )

        hit, = index.search(log)
        self.assertEqual(
            {key: hit[key] for key in ("id", "team", "log", "resolution")},
            {"id": "a", "team": "test", "log": log, "resolution": None},
        )
        self.assertGreater(hit["score"], 0.9)

    def test_supplied_raw_logs_retrieve_their_original_records(self):
        corpus = Path(__file__).resolve().parents[1] / "data" / "01b_failure_logs.jsonl"
        records = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 59)
        self.assertEqual(sum(not row["resolution"].strip() for row in records), 3)
        index = FailureIndex.from_jsonl(corpus)

        for record in records:
            with self.subTest(failure_id=record["id"]):
                hits = index.retrieve(record["log"], k=5)["results"]
                by_id = {hit["id"]: hit for hit in hits}
                self.assertIn(record["id"], by_id)
                retrieved = by_id[record["id"]]
                self.assertEqual(retrieved["log"], record["log"])
                if record["resolution"].strip():
                    self.assertEqual(retrieved["resolution"], record["resolution"])
                else:
                    self.assertIsNone(retrieved["resolution"])

    def test_normalized_mode_resolves_abbreviation(self):
        rows = (
            ("a", "Allocator reports out of memory.", ""),
            ("b", "Sensor disconnected.", "Reconnect the sensor."),
        )
        self.assertEqual(self.index(*rows, mode="baseline").search("OOM"), [])
        self.assertEqual([hit["id"] for hit in self.index(*rows).search("OOM")], ["a"])

    def test_diagnostic_concepts_match_different_wordings(self):
        index = self.index(
            ("arithmetic", "Gradient monitor observed NaN.", "Inspect optimizer settings."),
            ("input", "Input check rejected a read.", "Repair dataset permissions."),
            ("registry", "Registry login rejected.", "Refresh the pull secret."),
        )
        queries = {
            "arithmetic": "optimizer arithmetic returned infinite values",
            "input": "unable to open the input parquet",
            "registry": "cannot fetch the container image",
        }
        for expected_id, query in queries.items():
            with self.subTest(expected_id=expected_id):
                self.assertEqual(index.search(query, k=1)[0]["id"], expected_id)

    def test_compositional_cues_in_conversational_questions(self):
        index = self.index(
            ("memory", "CudaError: OOM when writing weights.", "Try microbatching."),
            ("input", "Manifest dataset permissions are invalid.", "Recheck ownership."),
            ("arithmetic", "Loss is NaN.", "Compare numeric precision."),
            ("disk", "Scratch disk full.", "Remove cached artifacts."),
            ("library", "Undefined symbol in cuBLAS.", "Use a supported toolkit."),
        )
        cases = {
            "memory": "After warmup the graphics card has no remaining room for tensors, "
                      "although this experiment finished on our previous machine.",
            "input": "Every time I restart, one worker cannot see the mounted input directory "
                     "while everyone else carries on.",
            "arithmetic": "The graph looks fine at first but the cost function goes off the scale "
                          "once we switch to the new settings.",
            "disk": "The staging area is filling up partway through my experiment, and the next "
                    "copy will not land anywhere.",
            "library": "I updated one package this morning; now the dynamic linker cannot load "
                       "the extension it used to read without warnings.",
        }
        for expected_id, query in cases.items():
            with self.subTest(expected_id=expected_id):
                hits = index.search(query, k=1)
                self.assertEqual([hit["id"] for hit in hits], [expected_id])

    def test_indirect_descriptions_use_multiple_diagnostic_cues(self):
        index = self.index(
            ("memory", "OutOfMemoryError creating the compressed cache.", "Reduce the batch."),
            ("input", "PermissionError opening a parquet shard.", "Check the dataset mount."),
            ("arithmetic", "NaN in a parameter update.", "Monitor the learning rate."),
            ("sync", "NCCL collective timeout.", "Inspect the interconnect."),
            ("disk", "Scratch disk full.", "Clean temporary artifacts."),
            ("image", "Image pull unauthorized.", "Renew the registry credentials."),
            ("library", "Undefined symbol in libcudnn.", "Use a supported toolkit."),
        )
        cases = {
            "memory": "Tiny slices do work but midway through recording a fresh result "
                      "we have used up the few gigabytes the accelerator had free.",
            "input": "The data partition appeared on the coordinator earlier this morning. "
                     "From the execution environment it has apparently vanished altogether.",
            "arithmetic": "The score we are trying to minimize keeps climbing each round "
                          "even after we back off the adjustment we make each iteration.",
            "sync": "Half the replicas are waiting for a reply from the others, and "
                    "since this happened the whole experiment has been frozen.",
            "disk": "The checkpoint restart is fine at first. Later the export reports "
                    "there is nowhere at all to write the backup, even after another attempt.",
            "image": "The container setup will not reach the application entry point. "
                     "The request gets refused before its download can even begin.",
            "library": "After one package update, a native extension is asking for a "
                       "different release than the runtime currently provides.",
        }
        for expected_id, query in cases.items():
            with self.subTest(expected_id=expected_id):
                hits = index.search(query, k=1)
                self.assertEqual([hit["id"] for hit in hits], [expected_id])

    def test_longer_question_needs_more_than_one_ordinary_word(self):
        index = self.index(("a", "Quota warning on import.", "Adjust the integration."))
        self.assertEqual(index.search("quota tuition"), [])
        self.assertEqual([hit["id"] for hit in index.search("quota")], ["a"])

    def test_normal_inventory_question_is_not_diagnostic_evidence(self):
        index = self.index(("disk", "Scratch disk full.", "Clean temporary artifacts."))
        self.assertEqual(index.search("How much space is available on each disk?"), [])

    def test_quoted_routine_line_is_removed_without_hiding_real_failure(self):
        index = self.index(
            ("scheduler", "Scheduler capacity exhausted.", "Inspect node allocation."),
            ("a", "Queue blocked.", "Release the lock."),
        )
        routine = "I copied “INFO scheduler: job ref-11 placed on node n-2”"
        self.assertEqual(index.search(routine), [])
        self.assertEqual(
            [hit["id"] for hit in index.search(f"{routine}; a separate notice says queue blocked")],
            ["a"],
        )

    def test_shared_fix_transfers_bounded_evidence(self):
        rows = (
            ("b", "Ambiguous grammar.", "Update the parser."),
            ("a", "Unexpected cardinality.", "Update the parser."),
            ("c", "Unexpected tab.", ""),
        )
        enhanced = self.index(*rows).search("cardinality")
        self.assertEqual([hit["id"] for hit in enhanced], ["a", "b"])
        self.assertGreater(enhanced[0]["score"], enhanced[1]["score"])
        baseline = self.index(*rows, mode="baseline").search("cardinality")
        self.assertEqual([hit["id"] for hit in baseline], ["a"])

    def test_no_match_with_unrelated_or_routine_text(self):
        index = self.index(("a", "INFO epoch 4 started\nSchema violation.", ""))
        for text in ("", "Do you offer parking vouchers?", "INFO epoch 5 started", "job error"):
            with self.subTest(text=text):
                self.assertEqual(index.search(text), [])

    def test_tied_scores_use_id_and_respect_limit(self):
        index = self.index(("z", "Queue blocked.", ""), ("a", "Queue blocked.", None))
        self.assertEqual([hit["id"] for hit in index.search("queue", k=1)], ["a"])
        self.assertEqual([hit["id"] for hit in index.search("queue")], ["a", "z"])

    def test_retrieve_reports_separate_explicit_and_inferred_alternatives(self):
        index = self.index(
            ("memory", "CUDA ran out of memory.", "Reduce batch size."),
            ("memory-sibling", "OOM in attention layer.", "Reduce batch size."),
            ("disk", "Scratch disk full.", "Free temporary space."),
        )
        query = "Could be CUDA OOM, or the staging area is filling up before the save."
        response = index.retrieve(query, k=1)
        self.assertEqual(response["results"], index.search(query, k=1))
        self.assertEqual(set(response), {"results", "ambiguity"})
        alternatives = response["ambiguity"]["alternatives"]
        self.assertEqual({hit["id"] for hit in alternatives}, {"memory", "disk"})
        self.assertEqual(
            {hit["resolution"] for hit in alternatives},
            {"Reduce batch size.", "Free temporary space."},
        )
        for hit in alternatives:
            self.assertEqual(set(hit), {"id", "team", "log", "resolution", "score"})

    def test_retrieve_ignores_diagnostic_cues_split_between_record_fields(self):
        index = self.index(
            ("memory", "CUDA OOM during a forward pass.", "Reduce batch size and retry."),
            ("crossed", "Scratch volume status checked.", "The window was packed."),
        )
        query = "Was it OOM or scratch disk full?"
        self.assertEqual(index.retrieve(query), {"results": index.search(query)})

    def test_retrieve_matches_optional_articles_without_reinstating_negated_aliases(self):
        index = self.index(
            ("memory", "CUDA ran out of memory.", "Reduce batch size."),
            ("disk", "Scratch disk full.", "Free temporary space."),
        )
        query = "Could it be OOM or out of the storage space?"
        response = index.retrieve(query)
        self.assertEqual(
            {hit["id"] for hit in response["ambiguity"]["alternatives"]},
            {"memory", "disk"},
        )
        negated = "Look into OOM; not out of the storage space."
        self.assertEqual(index.retrieve(negated), {"results": index.search(negated)})

    def test_retrieve_leaves_narrow_and_unrelated_responses_unchanged(self):
        index = self.index(
            ("memory", "CUDA ran out of memory.", "Reduce batch size."),
            ("disk", "Scratch disk full.", "Free temporary space."),
            ("null", "Data rows have unequal dimensions.", None),
        )
        for query in (
            "CUDA out of memory",
            "not OOM; the scratch disk is full",
            "Data rows have unequal dimensions",
        ):
            with self.subTest(query=query):
                self.assertEqual(index.retrieve(query), {"results": index.search(query)})
        self.assertEqual(index.retrieve("What are the cafeteria hours?"), {"results": []})
        unknown, = index.retrieve("Data rows have unequal dimensions")["results"]
        self.assertIsNone(unknown["resolution"])

    def test_retrieve_surfaces_distinct_remedies_for_an_identical_raw_log(self):
        raw = "Connection stalled while waiting for response."
        index = self.index(
            ("z", raw, "Restart the upstream service."),
            ("b", raw, "Reset the local client."),
            ("a", raw, " restart the upstream service. "),
            ("missing", raw, ""),
        )
        response = index.retrieve(raw, k=1)
        self.assertEqual(response["results"], index.search(raw, k=1))
        self.assertEqual(
            [hit["id"] for hit in response["ambiguity"]["alternatives"]],
            ["a", "b"],
        )
        self.assertEqual(index.retrieve("response"), {"results": index.search("response")})

    def test_retrieve_preserves_baseline_and_rejects_generic_ambiguity(self):
        duplicates = (("a", "Error", "First."), ("b", "Error", "Second."))
        index = self.index(*duplicates)
        self.assertEqual(index.retrieve("Error"), {"results": []})
        baseline = self.index(*duplicates, mode="baseline")
        self.assertEqual(baseline.retrieve("Error"), {"results": baseline.search("Error")})

    def test_invalid_input(self):
        index = self.index(("a", "A sensor disconnected.", ""))
        for limit in (0, 21, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                index.search("sensor", k=limit)
        with self.assertRaises(ValueError):
            index.search(None)
        with self.assertRaisesRegex(ValueError, "Duplicate ID"):
            self.index(("a", "An error.", ""), ("a", "Another error.", ""))


if __name__ == "__main__":
    unittest.main()
