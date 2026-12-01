from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from broker.provider import FakeProvider
from broker.replay import compare_packing, read_trace, replay_policy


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

    def test_packing_matrix_reports_each_policy_and_strict_guardrail(self):
        trace = self.load_trace()
        observed = set()

        def replay(
            rows, *, idle_seconds, provider, isolate_teams,
            queue_sizing, reserved_backfill, include_upgrade_metrics,
        ):
            self.assertEqual(rows, trace.rows)
            self.assertEqual(idle_seconds, 300)
            self.assertTrue(include_upgrade_metrics)
            observed.add((provider.seed, isolate_teams, queue_sizing, reserved_backfill))
            high_p95 = (599, 600, 601)[provider.seed]
            if not queue_sizing and not reserved_backfill and isolate_teams:
                high_p95 = None
            elif queue_sizing and reserved_backfill:
                high_p95 = 599
            return {
                "cost": {"provider_cost": 12 + provider.seed},
                "teams": {"alpha": {"wait_seconds": {"p95": 450}}, "beta": {"wait_seconds": {"p95": 600}}},
                "upgrade_metrics": {
                    "high_priority_p95_seconds": high_p95,
                    "starts_within_10_minutes": 4,
                    "gpu_utilization": 0.5,
                },
            }

        with patch("broker.replay.replay_policy", side_effect=replay) as replay_mock:
            report = compare_packing(trace)
        self.assertEqual(replay_mock.call_count, 24)
        self.assertEqual(observed, {
            (seed, isolation, sizing, backfill)
            for seed in (0, 1, 2)
            for isolation in (False, True)
            for sizing in (False, True)
            for backfill in (False, True)
        })
        self.assertEqual(report["accepted_rows"], 5)
        self.assertEqual(report["high_priority_guardrail"], {
            "metric": "high_priority_p95_seconds", "comparison": "<", "threshold_seconds": 600,
        })

        runs = {(run["isolation"], run["policy"], run["seed"]): run for run in report["runs"]}
        summaries = {(row["isolation"], row["policy"]): row for row in report["guardrail_summary"]}
        self.assertEqual((len(runs), len(summaries)), (24, 8))
        equal_threshold = runs["shared", "sizing_only", 1]
        self.assertEqual(equal_threshold["team_p95_seconds"], {"alpha": 450, "beta": 600})
        self.assertEqual(equal_threshold["provider_cost"], 13)
        self.assertEqual(equal_threshold["gpu_utilization"], 0.5)
        self.assertEqual(equal_threshold["starts_within_10_minutes"], 4)
        self.assertEqual(equal_threshold["high_priority_p95_seconds"], 600)
        self.assertIs(equal_threshold["high_priority_guardrail_pass"], False)
        self.assertIs(runs["shared", "sizing_only", 0]["high_priority_guardrail_pass"], True)
        self.assertIsNone(runs["isolated", "default", 0]["high_priority_guardrail_pass"])
        self.assertEqual(summaries["shared", "sizing_only"]["seeds_failed"], [1, 2])
        self.assertIs(summaries["shared", "sizing_only"]["passed_all_seeds"], False)
        self.assertEqual(summaries["shared", "combined"]["seeds_passed"], [0, 1, 2])
        self.assertIs(summaries["shared", "combined"]["passed_all_seeds"], True)
        self.assertEqual(summaries["isolated", "default"]["seeds_not_evaluated"], [0, 1, 2])
        self.assertIsNone(summaries["isolated", "default"]["passed_all_seeds"])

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
