from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from broker.core import Broker
from broker.provider import FakeProvider


class SchedulingModeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db_path = Path(directory.name) / "broker.sqlite3"

    def open_broker(self, policy, *, capacity_windows=()):
        provider = FakeProvider(
            boot_delay_seconds=240,
            capacity_windows=capacity_windows,
            capacity_outage_probability=0,
            boot_failure_probability=0,
        )
        return Broker(self.db_path, provider=provider, scheduling_policy=policy, idle_seconds=0)

    def submit(self, broker, key, *, team="vision", priority="normal", gpus=1, seconds=60):
        return broker.submit(
            team=team, gpus=gpus, estimated_seconds=seconds, priority=priority, client_key=key
        )

    def test_balanced_old_low_priority_job_can_overtake_fresh_high(self):
        broker = self.open_broker("balanced", capacity_windows=((0, 20_000),))
        low = self.submit(broker, "waiting", priority="low")
        broker.advance_to(14_401)
        high = self.submit(broker, "urgent", priority="high")
        self.assertEqual([job.id for job in broker.list_queue()], [low.id, high.id])

    def test_balanced_equal_scores_favor_team_with_less_lifetime_gpu_use(self):
        broker = self.open_broker("balanced", capacity_windows=((360, 1_000),))
        completed = self.submit(broker, "completed", team="experienced")
        broker.advance_to(360)
        self.assertEqual(broker.get(completed.id).status, "succeeded")

        first = self.submit(broker, "first", team="experienced")
        second = self.submit(broker, "second", team="new")
        self.assertEqual([job.id for job in broker.list_queue()], [second.id, first.id])

    def test_latency_first_is_strict_priority_then_fifo(self):
        broker = self.open_broker("latency-first", capacity_windows=((0, 20_000),))
        low = self.submit(broker, "waiting", priority="low")
        broker.advance_to(14_401)
        first = self.submit(broker, "older-normal", seconds=600)
        broker.advance_to(14_402)
        second = self.submit(broker, "newer-normal", seconds=20)
        high = self.submit(broker, "urgent", priority="high")
        self.assertEqual([job.id for job in broker.list_queue()], [high.id, first.id, second.id, low.id])

    def test_latency_first_provisions_distinct_nodes_after_restart(self):
        broker = self.open_broker("latency-first")
        first = self.submit(broker, "first", gpus=2)
        broker = Broker(self.db_path)
        second = self.submit(broker, "second", gpus=2)
        self.assertEqual(len(broker.list_nodes()), 2)

        broker.advance_to(240)
        first, second = broker.get(first.id), broker.get(second.id)
        self.assertEqual((first.status, second.status), ("running", "running"))
        self.assertNotEqual(first.node_id, second.node_id)


if __name__ == "__main__":
    unittest.main()
