from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from broker.billing import cost_report
from broker.core import Broker
from broker.provider import FakeProvider


class BillingTests(unittest.TestCase):
    def setUp(self):
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.database = Path(temporary_directory.name) / "billing.sqlite3"

    def open_broker(self, **provider_options):
        return Broker(
            self.database,
            idle_seconds=14,
            provider=FakeProvider(
                boot_delay_seconds=240,
                capacity_outage_probability=0,
                boot_failure_probability=0,
                **provider_options,
            ),
        )

    def submit(self, broker, key, *, team="vision", gpus=1, duration=60, outcome="succeeded"):
        return broker.submit(
            client_key=key,
            team=team,
            gpus=gpus,
            estimated_seconds=duration,
            simulated_outcome=outcome,
        )

    def test_live_cost_clips_to_the_clock_and_defers_the_minimum(self):
        broker = self.open_broker()
        self.submit(broker, "running")
        broker.advance_to(250)

        report = cost_report(broker, start=230, end=1_000)
        self.assertEqual(report["as_of"], 250)
        self.assertEqual((report["start"], report["end"]), (230, 1_000))
        self.assertAlmostEqual(report["provider_cost"], 20 / 3_600)
        self.assertAlmostEqual(report["breakdown"]["boot"], 10 / 3_600)
        self.assertAlmostEqual(report["breakdown"]["active"], 10 / 3_600)
        self.assertEqual(report["breakdown"]["idle"], 0)
        self.assertEqual(report["breakdown"]["minimum"], 0)
        self.assertAlmostEqual(report["teams"]["vision"]["gpu_hours"], 10 / 3_600)
        self.assertAlmostEqual(report["teams"]["vision"]["cost"], 10 / 3_600)
        self.assertAlmostEqual(report["shared_overhead_cost"], 10 / 3_600)

    def test_adjacent_windows_reconcile_the_minimum_after_restart(self):
        broker = self.open_broker()
        self.submit(broker, "short")
        broker.advance_to(315)
        broker = Broker(self.database)

        full = cost_report(broker, start=0, end=315)
        self.assertEqual(full["as_of"], 315)
        self.assertAlmostEqual(full["provider_cost"], 600 / 3_600)
        self.assertAlmostEqual(full["breakdown"]["boot"], 240 / 3_600)
        self.assertAlmostEqual(full["breakdown"]["active"], 60 / 3_600)
        self.assertAlmostEqual(full["breakdown"]["idle"], 15 / 3_600)
        self.assertAlmostEqual(full["breakdown"]["minimum"], 285 / 3_600)
        self.assertAlmostEqual(full["teams"]["vision"]["gpu_hours"], 60 / 3_600)
        self.assertAlmostEqual(full["teams"]["vision"]["cost"], 60 / 3_600)
        self.assertAlmostEqual(full["shared_overhead_cost"], 540 / 3_600)

        earlier = cost_report(broker, start=0, end=314)
        closing = cost_report(broker, start=314, end=315)
        after = cost_report(broker, start=315, end=1_000)
        self.assertEqual(earlier["breakdown"]["minimum"], 0)
        self.assertAlmostEqual(closing["breakdown"]["minimum"], 285 / 3_600)
        self.assertAlmostEqual(closing["breakdown"]["idle"], 1 / 3_600)
        self.assertAlmostEqual(earlier["provider_cost"] + closing["provider_cost"], full["provider_cost"])
        self.assertEqual(after["provider_cost"], 0)
        self.assertEqual(after["teams"], {})

    def test_overlapping_jobs_share_active_spend_and_keep_non_success_usage(self):
        broker = self.open_broker()
        failed = self.submit(broker, "fails", gpus=2, duration=120, outcome="failed")
        cancelled = self.submit(broker, "cancels", team="speech", duration=120)
        broker.advance_to(300)
        broker.cancel(cancelled.id)
        broker.advance_to(360)
        self.assertEqual(broker.get(failed.id).status, "failed")
        self.assertEqual(broker.get(cancelled.id).status, "cancelled")

        report = cost_report(broker, start=270, end=330)
        self.assertAlmostEqual(report["provider_cost"], 4.50 * 60 / 3_600)
        self.assertAlmostEqual(report["breakdown"]["active"], report["provider_cost"])
        self.assertEqual(report["breakdown"]["idle"], 0)
        self.assertAlmostEqual(report["teams"]["vision"]["gpu_hours"], 2 * 60 / 3_600)
        self.assertAlmostEqual(report["teams"]["vision"]["cost"], 0.50 * 4.50 * 60 / 3_600)
        self.assertAlmostEqual(report["teams"]["speech"]["gpu_hours"], 30 / 3_600)
        self.assertAlmostEqual(report["teams"]["speech"]["cost"], 0.25 * 4.50 * 30 / 3_600)
        team_cost = sum(team["cost"] for team in report["teams"].values())
        self.assertAlmostEqual(report["shared_overhead_cost"], report["provider_cost"] - team_cost)

    def test_failed_boot_bills_and_rejected_launches_and_queued_cancellations_do_not(self):
        broker = self.open_broker(capacity_windows=((0, 120),), fail_launches=(3,))
        self.submit(broker, "will-retry")
        queued = self.submit(broker, "queued", team="nlp")
        broker.cancel(queued.id)
        broker.advance_to(1_020)

        rejected = cost_report(broker, start=0, end=120)
        self.assertEqual(rejected["provider_cost"], 0)
        failed = cost_report(broker, start=120, end=1_020)
        self.assertAlmostEqual(failed["provider_cost"], 900 / 3_600)
        self.assertAlmostEqual(failed["breakdown"]["boot"], failed["provider_cost"])
        self.assertAlmostEqual(failed["shared_overhead_cost"], failed["provider_cost"])
        self.assertEqual(failed["breakdown"]["minimum"], 0)
        self.assertEqual(failed["teams"], {})

    def test_invalid_windows_are_rejected(self):
        broker = self.open_broker()
        for start, end in [(-1, 30), (0, 0), (20, 10), (False, 5), (0, 2.5)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                cost_report(broker, start=start, end=end)


if __name__ == "__main__":
    unittest.main()
