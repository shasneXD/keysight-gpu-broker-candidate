from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from broker.provider import FakeProvider
from broker.replay import read_trace, replay_policy


TRACE = """submitted_at,team,gpus,estimated_minutes,actual_minutes,priority,outcome
2025-03-02T17:01:00-07:00,alpha,4,40,1,normal,succeeded
2025-03-03T00:00:00Z,alpha,2,20,2,normal,failed
2025-03-03T00:00:00Z,alpha,2,20,2,normal,failed
2025-03-03T00:00:00Z,beta,8,30,3,normal,cancelled
2025-03-03T00:00:00Z,gamma,16,20,5,normal,succeeded
invalid-time,gamma,1,20,5,normal,succeeded
2025-03-03T00:06:00Z,alpha,1,15,1,normal,succeeded
"""


class ReplayTests(unittest.TestCase):
    def load_trace(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.csv"
            path.write_text(TRACE, encoding="utf-8")
            return read_trace(path)

    def test_uses_physical_line_numbers_and_preserves_exact_repeats(self):
        trace = self.load_trace()
        self.assertEqual([row.line for row in trace.rows], [3, 4, 5, 2, 8])
        self.assertEqual(trace.exact_repeats_retained, 1)
        self.assertEqual([row["line"] for row in trace.excluded_rows], [6, 7])
        self.assertIn("unsupported GPU request 16", trace.excluded_rows[0]["reason"])
        self.assertIn("submitted_at", trace.excluded_rows[1]["reason"])
        self.assertEqual(trace.rows[3].submitted_at - trace.rows[0].submitted_at, 60)
        self.assertEqual(trace.rows[0].estimated_seconds, 1_200)
        self.assertEqual(trace.rows[0].actual_seconds, 120)

    def test_replay_uses_actual_outcomes_and_durations_and_drains_costs(self):
        trace = self.load_trace()
        provider = FakeProvider(
            boot_delay_seconds=240,
            capacity_outage_probability=0,
            boot_failure_probability=0,
        )
        result = replay_policy(trace.rows, idle_seconds=0, provider=provider)
        self.assertEqual(result["job_outcomes"], {"cancelled": 1, "failed": 2, "succeeded": 2})
        self.assertEqual(result["node_outcomes"], {"terminated": 3})
        self.assertEqual(result["end_utc"], "2025-03-03T00:07:01Z")
        self.assertEqual(result["teams"]["alpha"]["jobs"], 4)
        self.assertEqual(result["teams"]["alpha"]["wait_seconds"], {"p50": 240, "p95": 240, "p99": 240})
        costs = result["cost"]
        self.assertAlmostEqual(costs["teams"]["alpha"]["gpu_hours"], 13 / 60, places=5)
        self.assertAlmostEqual(costs["teams"]["beta"]["gpu_hours"], 0.4, places=5)
        self.assertAlmostEqual(costs["provider_cost"], (4.5 * 2 + 8.5) / 6, places=2)

    def test_replay_detects_a_provider_that_never_accepts_launches(self):
        trace = self.load_trace()
        with patch("broker.replay.MAX_STALLED_SECONDS", 120):
            with self.assertRaisesRegex(RuntimeError, "no progress"):
                replay_policy(
                    trace.rows[:1],
                    idle_seconds=0,
                    provider=FakeProvider(capacity_outage_probability=1),
                )


if __name__ == "__main__":
    unittest.main()
