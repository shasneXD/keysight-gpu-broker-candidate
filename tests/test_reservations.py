import unittest

from broker.reservations import NodeForecast, SlotReservation, choose_reservation, may_backfill


class ReservationTests(unittest.TestCase):
    def test_earliest_node_after_accumulating_gpu_releases(self):
        nodes = (
            NodeForecast("n-later", 0, ((130, 4),)),
            NodeForecast("n-first", 1, ((140, 4), (120, 2), (110, 1))),
        )
        self.assertEqual(choose_reservation(100, 4, nodes), SlotReservation("n-first", 120))

    def test_stable_id_breaks_tied_forecasts(self):
        nodes = (
            NodeForecast("n-z", 2, ((130, 2),)),
            NodeForecast("n-b", 0, ((130, 1), (130, 3))),
        )
        expected = SlotReservation("n-b", 130)
        self.assertEqual(choose_reservation(100, 4, iter(nodes)), expected)
        self.assertEqual(choose_reservation(100, 4, reversed(nodes)), expected)

    def test_fit_now_and_overdue_predicted_releases(self):
        self.assertEqual(
            choose_reservation(100, 4, (NodeForecast("n-free", 4, ((120, 4),)),)),
            SlotReservation("n-free", 100),
        )
        self.assertEqual(
            choose_reservation(100, 4, (NodeForecast("n-overdue", 1, ((90, 3),)),)),
            SlotReservation("n-overdue", 100),
        )

    def test_capacity_cannot_be_pooled_across_nodes(self):
        nodes = (
            NodeForecast("n1", 1, ((120, 3),)),
            NodeForecast("n2", 4, ()),
        )
        self.assertIsNone(choose_reservation(100, 8, nodes))
        self.assertIsNone(choose_reservation(100, 4, ()))

    def test_backfill_only_protects_the_reserved_node_and_start(self):
        slot = SlotReservation("n-protected", 130)
        self.assertTrue(may_backfill(slot, node_id="n-protected", now=100, estimated_seconds=30))
        self.assertFalse(may_backfill(slot, node_id="n-protected", now=100, estimated_seconds=31))
        self.assertFalse(may_backfill(slot, node_id="n-protected", now=140, estimated_seconds=1))
        self.assertTrue(may_backfill(slot, node_id="n-other", now=100, estimated_seconds=300))
        self.assertTrue(may_backfill(None, node_id="n-protected", now=100, estimated_seconds=300))


if __name__ == "__main__":
    unittest.main()
