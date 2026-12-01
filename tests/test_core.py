from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest

from broker.billing import cost_report
from broker.core import Broker, IdempotencyConflict
from broker.provider import FakeProvider


class BrokerCoreTests(unittest.TestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.database = Path(temporary_directory.name) / "broker.sqlite3"

    def open_broker(self, *, capacity_windows=(), fail_launches=(), **settings):
        provider = FakeProvider(
            boot_delay_seconds=240,
            capacity_windows=capacity_windows,
            fail_launches=fail_launches,
            capacity_outage_probability=0,
            boot_failure_probability=0,
        )
        return Broker(self.database, provider=provider, **settings)

    def submit(
        self,
        broker,
        key,
        *,
        team="vision",
        gpus=4,
        duration=900,
        priority="normal",
        actual_seconds=None,
    ):
        return broker.submit(
            team=team,
            gpus=gpus,
            estimated_seconds=duration,
            priority=priority,
            client_key=key,
            actual_seconds=actual_seconds,
        )

    def test_repeated_submission_and_payload_conflict_survive_restart(self):
        broker = self.open_broker()
        original = self.submit(broker, "training-run")
        duplicate = self.submit(broker, "training-run")
        self.assertEqual(duplicate.id, original.id)

        broker.advance_to(240)
        reopened = Broker(self.database)
        duplicate_after_restart = self.submit(reopened, "training-run")
        self.assertEqual(duplicate_after_restart.id, original.id)
        self.assertEqual(duplicate_after_restart.status, "running")
        with self.assertRaises(IdempotencyConflict):
            self.submit(reopened, "training-run", gpus=8)
        self.assertEqual(len(reopened.list_jobs()), 1)
        self.assertEqual(len(reopened.list_nodes()), 1)

    def test_concurrent_submissions_with_one_key_create_one_job(self):
        broker = self.open_broker()
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = list(pool.map(lambda _: self.submit(broker, "one-key"), range(8)))

        self.assertEqual(len({job.id for job in jobs}), 1)
        self.assertEqual(len(broker.list_jobs()), 1)
        self.assertEqual(len(broker.list_nodes()), 1)

    def test_capacity_burst_keeps_job_queued_then_recovers(self):
        broker = self.open_broker(capacity_windows=((0, 120),))
        job = self.submit(broker, "capacity-retry")

        broker.advance_to(119)
        self.assertEqual(broker.get(job.id).status, "queued")
        self.assertEqual(broker.list_nodes(), [])

        broker.advance_to(600)
        recovered = broker.get(job.id)
        (node,) = broker.list_nodes()
        self.assertEqual(recovered.status, "running")
        self.assertGreaterEqual(node.launched_at, 120)
        self.assertEqual(recovered.started_at, node.launched_at + 240)

    def test_accepted_boot_failure_stays_in_history_and_job_retries(self):
        broker = self.open_broker(fail_launches=(1,))
        job = self.submit(broker, "boot-retry")
        (first_node,) = broker.list_nodes()

        broker.advance_to(899)
        self.assertEqual(broker.get(job.id).status, "queued")
        self.assertEqual(broker.list_nodes()[0].status, "booting")
        broker.advance_to(1_400)

        recovered = broker.get(job.id)
        nodes = {node.id: node for node in broker.list_nodes()}
        failed = nodes[first_node.id]
        self.assertEqual(failed.status, "failed")
        self.assertEqual((failed.launched_at, failed.ended_at), (0, 900))
        self.assertEqual(recovered.status, "running")
        self.assertNotEqual(recovered.node_id, first_node.id)
        self.assertEqual(recovered.started_at, nodes[recovered.node_id].launched_at + 240)

    def test_cancel_queued_and_running_jobs_and_reuse_gpu_capacity(self):
        broker = self.open_broker()
        queued = self.submit(broker, "queued-cancel")
        cancelled_queued = broker.cancel(queued.id)
        self.assertEqual(cancelled_queued.status, "cancelled")
        self.assertIsNone(cancelled_queued.started_at)
        self.assertEqual(cancelled_queued.ended_at, 0)
        self.assertEqual(broker.list_queue(), [])

        to_cancel = self.submit(broker, "running-cancel")
        broker.advance_to(251)
        running = broker.get(to_cancel.id)
        self.assertEqual(running.status, "running")
        cancelled_running = broker.cancel(running.id)
        self.assertEqual(cancelled_running.status, "cancelled")
        self.assertEqual((cancelled_running.started_at, cancelled_running.ended_at), (240, 251))

        replacement = self.submit(broker, "reuse")
        self.assertEqual(replacement.status, "running")
        self.assertEqual(replacement.node_id, running.node_id)
        self.assertEqual(replacement.started_at, 251)
        self.assertEqual(broker.get(queued.id).status, "cancelled")

    def test_restart_preserves_clock_running_and_booting_nodes_and_idle_boundary(self):
        broker = self.open_broker(start_at=1_000, idle_seconds=30)
        medium_job = self.submit(broker, "before-restart", duration=30)
        broker.advance_to(1_240)
        large_job = self.submit(broker, "still-booting", gpus=8)
        broker.advance_to(1_250)
        medium_node_id = broker.get(medium_job.id).node_id
        persisted_nodes = broker.list_nodes()

        reopened = Broker(self.database)
        self.assertEqual(reopened.now, 1_250)
        self.assertEqual(reopened.list_nodes(), persisted_nodes)
        self.assertEqual(reopened.get(medium_job.id).status, "running")
        self.assertEqual(reopened.get(large_job.id).status, "queued")

        reopened.advance_to(1_300)
        completed = reopened.get(medium_job.id)
        self.assertEqual((completed.status, completed.ended_at), ("succeeded", 1_270))
        medium = {node.id: node for node in reopened.list_nodes()}[medium_node_id]
        self.assertEqual((medium.status, medium.idle_since), ("ready", 1_270))
        reopened.advance_to(1_301)
        terminated = {node.id: node for node in reopened.list_nodes()}[medium_node_id]
        self.assertEqual((terminated.status, terminated.ended_at), ("terminated", 1_301))
        self.assertEqual(terminated.launched_at, 1_000)

        reopened.advance_to(1_480)
        again = Broker(self.database)
        self.assertEqual(again.get(large_job.id).started_at, 1_480)
        self.assertIn(terminated, again.list_nodes())
        third_job = self.submit(again, "provider-settings")
        self.assertEqual(third_job.status, "queued")
        again.advance_to(1_720)
        self.assertEqual(again.get(third_job.id).started_at, 1_720)

    def test_packs_jobs_on_one_node_but_does_not_combine_separate_nodes(self):
        broker = self.open_broker(idle_seconds=900)
        first_medium = self.submit(broker, "first-medium")
        second_medium = self.submit(broker, "second-medium")
        broker.advance_to(240)
        self.assertEqual(broker.get(first_medium.id).status, "running")
        self.assertEqual(broker.get(second_medium.id).status, "running")
        self.assertNotEqual(
            broker.get(first_medium.id).node_id, broker.get(second_medium.id).node_id
        )
        broker.advance_to(241)
        failed = broker.complete(first_medium.id, outcome="failed")
        self.assertEqual((failed.status, failed.ended_at), ("failed", 241))
        broker.complete(second_medium.id)

        first_half = self.submit(broker, "half-a", gpus=2)
        second_half = self.submit(broker, "half-b", gpus=2)
        self.assertEqual(first_half.status, "running")
        self.assertEqual(second_half.status, "running")
        self.assertEqual(first_half.node_id, second_half.node_id)
        broker.advance_to(242)
        broker.complete(first_half.id)
        broker.complete(second_half.id)

        large = self.submit(broker, "cannot-combine-two-mediums", gpus=8)
        self.assertEqual(large.status, "queued")
        broker.advance_to(482)
        large = broker.get(large.id)
        self.assertEqual((large.status, large.started_at), ("running", 482))
        nodes = {node.id: node for node in broker.list_nodes()}
        self.assertEqual(nodes[large.node_id].node_type, "gpu-l")

    def test_ten_node_cap_includes_booting_and_reuses_freed_node(self):
        broker = self.open_broker()
        jobs = [self.submit(broker, f"capacity-{i}", gpus=8) for i in range(11)]
        self.assertEqual(len(broker.list_nodes()), 10)
        self.assertTrue(all(node.status == "booting" for node in broker.list_nodes()))
        broker.advance_to(240)

        running = [broker.get(job.id) for job in jobs if broker.get(job.id).status == "running"]
        self.assertEqual(len(running), 10)
        (queued,) = broker.list_queue()
        broker.advance_to(241)
        broker.complete(running[0].id)
        replacement = broker.get(queued.id)
        self.assertEqual(replacement.status, "running")
        self.assertEqual(replacement.node_id, running[0].node_id)
        self.assertEqual(len(broker.list_nodes()), 10)

    def test_queue_uses_priority_team_load_and_estimate_without_preempting(self):
        broker = self.open_broker()
        loaded = [self.submit(broker, f"loaded-{i}", team="loaded", gpus=8) for i in range(8)]
        holders = [self.submit(broker, f"holder-{i}", team="holder", gpus=8) for i in range(2)]
        broker.advance_to(240)

        loaded_normal = self.submit(broker, "loaded-normal", team="loaded", gpus=8, duration=5)
        unloaded_low = self.submit(
            broker, "unloaded-low", team="unloaded", gpus=8, duration=1, priority="low"
        )
        long_estimate = self.submit(
            broker, "long-estimate", team="fresh", gpus=8, duration=60, actual_seconds=1
        )
        loaded_high = self.submit(
            broker, "loaded-high", team="loaded", gpus=8, duration=120, priority="high"
        )
        short_estimate = self.submit(
            broker, "short-estimate", team="fresh", gpus=8, duration=30, actual_seconds=120
        )

        self.assertEqual(
            [job.id for job in broker.list_queue()],
            [job.id for job in (loaded_high, short_estimate, long_estimate, loaded_normal, unloaded_low)],
        )
        self.assertTrue(all(broker.get(job.id).status == "running" for job in loaded + holders))

        broker.advance_to(241)
        broker.complete(holders[0].id)
        self.assertEqual(broker.get(loaded_high.id).started_at, 241)
        self.assertEqual(broker.get(short_estimate.id).status, "queued")
        broker.complete(holders[1].id)
        self.assertEqual(broker.get(short_estimate.id).started_at, 241)
        self.assertEqual(broker.get(long_estimate.id).status, "queued")
        self.assertEqual(broker.get(loaded_normal.id).status, "queued")

    def test_dispatch_rebalances_team_load_after_each_placement(self):
        broker = self.open_broker(capacity_windows=((241, 600),))
        incumbent = self.submit(broker, "incumbent", team="incumbent", gpus=4, duration=300)
        broker.advance_to(241)
        team_a = [
            self.submit(broker, f"a-{i}", team="a", gpus=1, duration=60)
            for i in range(4)
        ]
        team_b = self.submit(broker, "b", team="b", gpus=1, duration=120)

        broker.advance_to(539)
        self.assertEqual(
            [job.id for job in broker.list_queue()], [job.id for job in [*team_a, team_b]]
        )
        self.assertEqual(len(broker.list_nodes()), 1)

        broker.advance_to(540)
        self.assertEqual(broker.get(incumbent.id).ended_at, 540)
        running = [job for job in broker.list_jobs() if job.status == "running"]
        self.assertEqual(Counter(job.team for job in running), {"a": 3, "b": 1})
        self.assertEqual({job.started_at for job in running}, {540})
        self.assertEqual([job.id for job in broker.list_queue()], [team_a[-1].id])

    def test_queue_sizing_packs_an_unserved_mix_into_one_new_slot(self):
        broker = self.open_broker(queue_sizing=True, capacity_windows=((241, 400),))
        for index in range(8):
            self.submit(broker, f"incumbent-{index}", gpus=1, duration=2_000)
        broker.advance_to(241)

        queued = [
            self.submit(broker, "needs-four", gpus=4, duration=100),
            self.submit(broker, "needs-two-a", gpus=2, duration=200),
            self.submit(broker, "needs-two-b", gpus=2, duration=300),
        ]
        self.assertTrue(all(job.status == "queued" for job in queued))
        broker.advance_to(421)
        self.assertEqual(len(broker.list_nodes()), 9)
        (booting,) = [node for node in broker.list_nodes() if node.status == "booting"]
        self.assertEqual((booting.node_type, booting.gpus), ("gpu-l", 8))

        reopened = Broker(self.database)
        reopened.advance_to(661)
        placed = [reopened.get(job.id) for job in queued]
        self.assertEqual({job.node_id for job in placed}, {booting.id})
        self.assertEqual({job.started_at for job in placed}, {661})

    def test_reserved_backfill_accepts_short_estimate_and_protects_wide_job(self):
        broker = self.open_broker(reserved_backfill=True)
        primer = self.submit(broker, "primer", gpus=8, duration=60)
        for index in range(9):
            self.submit(broker, f"incumbent-{index}", gpus=8, duration=3_000)
        broker.advance_to(300)
        blocker = self.submit(broker, "running-four", gpus=4, duration=120)
        self.assertEqual(blocker.node_id, broker.get(primer.id).node_id)

        broker.advance_to(301)
        wide = self.submit(broker, "older-wide", gpus=8, duration=600)
        self.assertEqual(wide.status, "queued")
        broker.advance_to(302)
        short = self.submit(broker, "short-backfill", gpus=2, duration=30)
        uncertain = self.submit(broker, "long-estimate", gpus=2, duration=300, actual_seconds=10)
        self.assertEqual((short.status, short.node_id), ("running", blocker.node_id))
        self.assertEqual(uncertain.status, "queued")

        reopened = Broker(self.database)
        reopened.advance_to(420)
        self.assertEqual(reopened.get(short.id).ended_at, 332)
        started = reopened.get(wide.id)
        self.assertEqual((started.status, started.node_id, started.started_at), ("running", blocker.node_id, 420))
        self.assertEqual(reopened.get(uncertain.id).status, "queued")

    def test_one_booting_wide_node_cannot_cover_two_queued_wide_jobs(self):
        broker = self.open_broker(reserved_backfill=True)
        ready_soon = self.submit(broker, "primer", team="primer", gpus=8, duration=60)
        for index in range(8):
            self.submit(broker, f"holder-{index}", team="holders", gpus=8, duration=3_000)
        broker.advance_to(300)
        self.submit(broker, "half", team="half", gpus=4, duration=60)

        broker.advance_to(301)
        first = self.submit(broker, "first-wide", team="first", gpus=8, duration=600)
        broker.advance_to(302)
        second = self.submit(broker, "second-wide", team="second", gpus=8, duration=600)
        broker.advance_to(303)
        younger = self.submit(broker, "younger", team="younger", gpus=1, duration=300)

        (booting,) = [node for node in broker.list_nodes() if node.status == "booting"]
        self.assertEqual((booting.gpus, booting.event_at), (8, 541))
        self.assertEqual(younger.status, "queued")
        self.assertEqual(len(broker.list_nodes()), 10)

        reopened = Broker(self.database)
        reopened.advance_to(360)
        placed = reopened.get(first.id)
        self.assertEqual(placed.started_at, 360)
        self.assertEqual(placed.node_id, reopened.get(ready_soon.id).node_id)
        reopened.advance_to(541)
        self.assertEqual(reopened.get(second.id).started_at, 541)
        self.assertEqual(reopened.get(younger.id).status, "queued")

    def test_reserved_wide_slot_blocks_a_younger_foreign_idle_eviction(self):
        broker = self.open_broker(isolate_teams=True, reserved_backfill=True)
        incumbent = self.submit(broker, "incumbent", team="wide", gpus=8, duration=60)
        for index in range(9):
            self.submit(broker, f"holder-{index}", team="holders", gpus=8, duration=3_000)
        broker.advance_to(241)
        older = self.submit(broker, "older-wide", team="wide", gpus=8, duration=600)
        broker.advance_to(242)
        younger = self.submit(broker, "younger-small", team="foreign", gpus=1, duration=30)

        self.assertEqual([job.id for job in broker.list_queue()], [younger.id, older.id])
        self.assertEqual(len(broker.list_nodes()), 10)
        incumbent_node = broker.get(incumbent.id).node_id
        broker.advance_to(300)

        dispatched = broker.get(older.id)
        self.assertEqual((dispatched.status, dispatched.node_id, dispatched.started_at),
                         ("running", incumbent_node, 300))
        self.assertEqual(broker.get(younger.id).status, "queued")
        self.assertEqual(len(broker.list_nodes()), 10)

    def test_one_job_restart_mid_run_preserves_events_and_bill(self):
        provider = FakeProvider(
            boot_delay_seconds=240,
            capacity_outage_probability=0,
            boot_failure_probability=0,
        )
        reference = Broker(self.database, provider=provider, idle_seconds=59)
        restart_path = self.database.with_name("mid-run-restart.sqlite3")
        interrupted = Broker(restart_path, provider=provider, idle_seconds=59)
        uninterrupted_job = self.submit(reference, "one-job", gpus=2, duration=60)
        submitted = self.submit(interrupted, "one-job", gpus=2, duration=60)
        self.assertEqual(submitted.id, uninterrupted_job.id)

        interrupted.advance_to(270)
        running = interrupted.get(submitted.id)
        (node,) = interrupted.list_nodes()
        self.assertEqual((running.status, running.started_at, running.due_at), ("running", 240, 300))
        self.assertEqual(running.node_id, node.id)
        before_restart = interrupted.snapshot()
        del interrupted

        resumed = Broker(restart_path)
        self.assertEqual(resumed.snapshot(), before_restart)
        retry = self.submit(resumed, "one-job", gpus=2, duration=60)
        self.assertEqual(retry.id, submitted.id)
        self.assertEqual(resumed.snapshot(), before_restart)

        reference.advance_to(360)
        resumed.advance_to(360)
        self.assertEqual(resumed.snapshot(), reference.snapshot())
        (finished,) = resumed.list_jobs()
        (terminated,) = resumed.list_nodes()
        self.assertEqual((finished.id, finished.status, finished.ended_at), (submitted.id, "succeeded", 300))
        self.assertEqual(finished.node_id, terminated.id)
        self.assertEqual((terminated.id, terminated.node_type, terminated.ended_at), (node.id, "gpu-m", 360))

        bill = cost_report(resumed, start=0, end=360)
        self.assertEqual(bill, cost_report(reference, start=0, end=360))
        self.assertAlmostEqual(bill["provider_cost"], 0.75)
        self.assertAlmostEqual(bill["teams"]["vision"]["gpu_hours"], 2 * 60 / 3600)
        self.assertAlmostEqual(bill["teams"]["vision"]["cost"], 0.0375)
        self.assertAlmostEqual(bill["shared_overhead_cost"], 0.7125)
        for start, end in ((0, 300), (300, 360)):
            with self.subTest(start=start, end=end):
                self.assertAlmostEqual(cost_report(resumed, start=start, end=end)["provider_cost"], 0.375)

    def test_isolation_packs_only_for_the_owner_and_swaps_idle_capacity_at_cap(self):
        broker = self.open_broker(
            isolate_teams=True, idle_seconds=900, capacity_windows=((241, 301),)
        )
        first = self.submit(broker, "a-1", team="a", gpus=2)
        second = self.submit(broker, "a-2", team="a", gpus=2)
        foreign = self.submit(broker, "b-1", team="b", gpus=2)
        for index in range(8):
            self.submit(broker, f"holder-{index}", team="holder", gpus=8)
        broker.advance_to(240)

        first_node = broker.get(first.id).node_id
        foreign_node = broker.get(foreign.id).node_id
        self.assertEqual(broker.get(second.id).node_id, first_node)
        self.assertNotEqual(foreign_node, first_node)
        self.assertEqual(len(broker.list_nodes()), 10)

        broker.advance_to(241)
        broker.complete(foreign.id)
        incoming = self.submit(broker, "c-1", team="c", gpus=1)
        broker.advance_to(300)
        broker = Broker(self.database)
        self.assertEqual(broker.get(incoming.id).status, "queued")
        self.assertEqual(
            {node.id: node.status for node in broker.list_nodes()}[foreign_node], "ready"
        )

        broker.advance_to(301)
        nodes = {node.id: node for node in broker.list_nodes()}
        self.assertEqual((nodes[foreign_node].status, nodes[foreign_node].ended_at), ("terminated", 301))
        self.assertEqual(sum(node.status in {"booting", "ready"} for node in nodes.values()), 10)
        broker.advance_to(541)
        placed = broker.get(incoming.id)
        self.assertEqual(placed.started_at, 541)
        self.assertNotIn(placed.node_id, {first_node, foreign_node})
        self.assertEqual(broker.get(first.id).status, "running")

    def test_aging_promotes_an_old_low_job_during_sustained_high_traffic(self):
        broker = self.open_broker(aging_seconds=30)
        incumbents = [
            self.submit(broker, f"holder-{index}", team="holder", gpus=8)
            for index in range(10)
        ]
        broker.advance_to(240)
        slow_high = self.submit(
            broker, "slow-high", team="high", gpus=8, duration=120, priority="high"
        )
        old_low = self.submit(broker, "low", team="low", gpus=8, duration=90, priority="low")
        broker.advance_to(250)
        high = [
            self.submit(broker, f"high-{index}", team="high", gpus=8, duration=15, priority="high")
            for index in range(6)
        ]
        broker.complete(incumbents[0].id)
        broker.advance_to(299)
        self.assertEqual([broker.get(job.id).started_at for job in high[:4]], [250, 265, 280, 295])
        self.assertEqual(broker.get(old_low.id).status, "queued")
        self.assertEqual(broker.list_queue()[0].id, high[4].id)

        broker = Broker(self.database)
        broker.advance_to(300)
        self.assertEqual(broker.list_queue()[0].id, old_low.id)
        broker.advance_to(310)
        self.assertEqual(broker.get(old_low.id).started_at, 310)
        self.assertEqual(broker.get(high[4].id).status, "queued")
        self.assertEqual(broker.get(slow_high.id).status, "queued")
        self.assertEqual(broker.get(incumbents[1].id).status, "running")

    def test_clock_partitions_and_restarts_preserve_workload_and_bill(self):
        provider = FakeProvider(
            boot_delay_seconds=240,
            capacity_windows=((0, 121),),
            fail_launches=(4,),
            capacity_outage_probability=0,
            boot_failure_probability=0,
        )
        reference = Broker(self.database, provider=provider, idle_seconds=20)
        restarted_path = self.database.with_name("restarted.sqlite3")
        restarted = Broker(restarted_path, provider=provider, idle_seconds=20)
        for broker in (reference, restarted):
            self.submit(broker, "vision-priority", priority="high", duration=240)
            self.submit(broker, "nlp-batch", team="nlp", gpus=2, duration=310)
            self.submit(broker, "vision-wide", gpus=8, duration=90, priority="low")
            self.submit(broker, "speech-small", team="speech", gpus=1, duration=170)

        finish = 2_600
        reference.advance_to(finish)
        for checkpoint in (59, 121, 179, 419, 540, 1_080, 1_320, finish):
            restarted.advance_to(checkpoint)
            restarted = Broker(restarted_path)

        self.assertEqual(reference.snapshot(), restarted.snapshot())
        self.assertTrue(all(job.status == "succeeded" for job in restarted.list_jobs()))
        failed = [node for node in restarted.list_nodes() if node.status == "failed"]
        self.assertEqual([(node.launched_at, node.ended_at) for node in failed], [(180, 1_080)])
        self.assertEqual(
            cost_report(reference, start=0, end=finish),
            cost_report(restarted, start=0, end=finish),
        )


if __name__ == "__main__":
    unittest.main()
