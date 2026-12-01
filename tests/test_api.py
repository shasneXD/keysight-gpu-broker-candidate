import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from broker.api import BrokerHTTPServer
from broker.core import Broker
from broker.provider import FakeProvider
from broker.retrieval import FailureIndex


class BrokerHTTPTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        broker = Broker(
            Path(directory.name) / "broker.sqlite3",
            idle_seconds=0,
            provider=FakeProvider(
                boot_delay_seconds=240,
                fail_launches=(2,),
                capacity_outage_probability=0,
                boot_failure_probability=0,
            ),
        )
        self.unknown_log = "Panadapter sampling oscillator lost synchronization."
        corpus = Path(directory.name) / "failures.jsonl"
        rows = [
            {
                "id": "recorded",
                "team": "nlp",
                "log": "Rate limiter blocked an upstream media request.",
                "resolution": "Raise the media request quota.",
            },
            {"id": "unknown", "team": "vision", "log": self.unknown_log, "resolution": ""},
            {
                "id": "image",
                "team": "vision",
                "log": "Image pull access denied while fetching a private registry image.",
                "resolution": "Refresh the image registry credentials.",
            },
            {
                "id": "dataset",
                "team": "nlp",
                "log": "FileNotFoundError: no such file or directory opening a training dataset.",
                "resolution": "Check the dataset mount and path.",
            },
        ]
        corpus.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        server = BrokerHTTPServer(("127.0.0.1", 0), broker, FailureIndex.from_jsonl(corpus))
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_address[1]}"

    def request(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        request = Request(
            self.url + path,
            method=method,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=3) as response:
                self.assertEqual(response.headers.get_content_type(), "application/json")
                return response.status, json.load(response)
        except HTTPError as error:
            with error:
                return error.code, json.load(error)

    def test_submit_get_queue_nodes_clock_and_cost(self):
        body = {"team": "vision", "gpus": 2, "estimated_seconds": 60, "client_key": "vision-run"}
        status, submitted = self.request("POST", "/jobs", body)
        self.assertEqual(status, 200)
        job_id = submitted["id"]
        self.assertEqual(submitted["status"], "queued")
        self.assertEqual(self.request("POST", "/jobs", body), (200, submitted))
        self.assertEqual(self.request("GET", "/queue"), (200, {"jobs": [submitted]}))
        self.assertEqual(self.request("GET", "/nodes")[1]["nodes"][0]["status"], "booting")

        self.assertEqual(self.request("POST", "/clock/advance", {"to": 240}), (200, {"now": 240}))
        self.assertEqual(self.request("GET", "/clock"), (200, {"now": 240}))
        self.assertEqual(self.request("GET", f"/jobs/{job_id}")[1]["status"], "running")
        self.assertEqual(self.request("GET", "/queue"), (200, {"jobs": []}))
        self.assertEqual(self.request("POST", "/clock/advance", {"to": 301})[0], 200)
        self.assertEqual(self.request("GET", f"/jobs/{job_id}")[1]["status"], "succeeded")
        self.assertEqual(self.request("GET", "/nodes")[1]["nodes"][0]["status"], "terminated")

        status, cost = self.request("GET", "/cost?start=0&end=301")
        self.assertEqual(status, 200)
        self.assertAlmostEqual(cost["provider_cost"], 0.75)
        self.assertAlmostEqual(cost["teams"]["vision"]["gpu_hours"], 2 * 60 / 3600)
        self.assertAlmostEqual(cost["teams"]["vision"]["cost"], 0.0375)
        self.assertAlmostEqual(cost["shared_overhead_breakdown"]["idle"], 0.00125)
        self.assertAlmostEqual(cost["shared_overhead_breakdown"]["unused_active_capacity"], 0.0375)

    def test_nodes_only_report_boot_failure_after_the_provider_event(self):
        job = {"team": "vision", "gpus": 1, "estimated_seconds": 60}
        for key in ("ready-boot", "failed-boot"):
            self.assertEqual(self.request("POST", "/jobs", {**job, "client_key": key})[0], 200)

        self.assertEqual(self.request("POST", "/clock/advance", {"to": 899})[0], 200)
        status, response = self.request("GET", "/nodes")
        self.assertEqual(status, 200)
        (booting,) = [node for node in response["nodes"] if node["status"] == "booting"]
        self.assertNotIn("will_fail", booting)
        self.assertNotIn("event_at", booting)
        self.assertEqual(booting["node_type"], "gpu-s")
        self.assertEqual(booting["launched_at"], 0)
        self.assertIsNone(booting["idle_since"])
        self.assertIsNone(booting["ended_at"])

        self.assertEqual(self.request("POST", "/clock/advance", {"to": 900})[0], 200)
        status, response = self.request("GET", "/nodes")
        self.assertEqual(status, 200)
        failed = next(node for node in response["nodes"] if node["id"] == booting["id"])
        self.assertEqual(failed, {**booting, "status": "failed", "ended_at": 900})

    def test_cancel_complete_and_errors(self):
        template = {"team": "nlp", "gpus": 1, "estimated_seconds": 100, "client_key": "cancel"}
        status, queued = self.request("POST", "/jobs", template)
        self.assertEqual(status, 200)
        self.assertEqual(self.request("POST", "/jobs", {**template, "gpus": 4})[0], 409)
        self.assertEqual(self.request("POST", "/jobs", {**template, "gpus": 3})[0], 400)
        self.assertEqual(self.request("POST", "/jobs", {**template, "actual_seconds": 1})[0], 400)
        self.assertEqual(self.request("POST", "/jobs", ["invalid"])[0], 400)
        self.assertEqual(self.request("GET", "/jobs/missing")[0], 404)
        self.assertEqual(self.request("GET", "/cost?start=0&start=1&end=100")[0], 400)

        cancel_path = f"/jobs/{queued['id']}/cancel"
        status, cancelled = self.request("POST", cancel_path)
        self.assertEqual(status, 200)
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(self.request("POST", cancel_path), (200, cancelled))

        _, other = self.request("POST", "/jobs", {**template, "client_key": "manual"})
        self.assertEqual(self.request("POST", "/clock/advance", {"to": 241})[0], 200)
        _, finished = self.request("POST", f"/jobs/{other['id']}/complete", {"outcome": "failed"})
        self.assertEqual(finished["status"], "failed")
        self.assertEqual(finished["ended_at"], 241)
        self.assertEqual(self.request("POST", f"/jobs/{other['id']}/cancel")[0], 409)

    def test_retrieve_accepts_questions_and_logs_and_preserves_missing_fixes(self):
        status, payload = self.request("POST", "/retrieve", {"query": "upstream rate limiter", "k": 1})
        self.assertEqual(status, 200)
        hit, = payload["results"]
        self.assertEqual(hit["id"], "recorded")
        self.assertEqual(hit["resolution"], "Raise the media request quota.")

        status, payload = self.request("POST", "/retrieve", {"query": self.unknown_log})
        self.assertEqual(status, 200)
        hit, = payload["results"]
        self.assertEqual(hit["log"], self.unknown_log)
        self.assertIsNone(hit["resolution"])
        self.assertEqual(
            self.request("POST", "/retrieve", {"query": "Could you reserve a table for lunch?"}),
            (200, {"results": []}),
        )
        self.assertEqual(self.request("POST", "/retrieve", {"query": "rate limiter", "k": True})[0], 400)

    def test_retrieve_includes_two_representatives_for_ambiguous_evidence(self):
        status, payload = self.request("POST", "/retrieve", {
            "query": "Image pull access denied or FileNotFoundError opening a training dataset.",
            "k": 1,
        })

        self.assertEqual(status, 200)
        self.assertEqual(len(payload["results"]), 1)
        alternatives = payload["ambiguity"]["alternatives"]
        self.assertEqual({hit["id"] for hit in alternatives}, {"image", "dataset"})
        self.assertTrue(all(hit["resolution"] for hit in alternatives))


if __name__ == "__main__":
    unittest.main()
