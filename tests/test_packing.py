import unittest

from broker.packing import choose_launch_capacity


class LaunchSizingTests(unittest.TestCase):
    def choose(self, request, queue=(), free=(), *, live=8):
        return choose_launch_capacity(
            request,
            iter(queue),
            iter(free),
            capacities=iter((8, 1, 4)),
            live_count=live,
            max_nodes=10,
        )

    def test_larger_node_packs_three_jobs_into_one_remaining_slot(self):
        self.assertEqual(self.choose(4, [2, 2], live=9), 8)

    def test_small_mix_must_fill_three_quarters_of_the_larger_node(self):
        self.assertEqual(self.choose(1, [2]), 4)
        self.assertEqual(self.choose(1, [1]), 1)
        self.assertEqual(self.choose(4, [2]), 8)
        self.assertEqual(self.choose(4, [1]), 4)

    def test_smallest_fitting_node_below_cap_threshold_or_without_backlog(self):
        self.assertEqual(self.choose(4, [2, 2], live=7), 4)
        self.assertEqual(self.choose(4), 4)
        self.assertEqual(self.choose(8, [4, 4]), 8)

    def test_capacity_already_available_does_not_trigger_enlargement(self):
        self.assertEqual(self.choose(4, [2, 2], [4]), 4)
        self.assertEqual(self.choose(4, [1, 2, 2], [2, 1, 2]), 4)

    def test_jobs_cannot_combine_free_slots_across_nodes(self):
        self.assertEqual(self.choose(4, [2, 2], [1, 1, 1, 1]), 8)

    def test_requests_without_a_fitting_node_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "No node can fit"):
            self.choose(16)


if __name__ == "__main__":
    unittest.main()
