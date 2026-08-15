"""Tests for the maximum-distance search."""

import unittest

from encoded.optimal_distance import feasible, max_distance, singleton_bound


class TestOptimalDistance(unittest.TestCase):
    def test_singleton_bound(self):
        # k <= n - 2(d-1)  =>  d <= (n-k)//2 + 1
        self.assertEqual(singleton_bound(4, 2), 2)
        self.assertEqual(singleton_bound(5, 1), 3)
        self.assertEqual(singleton_bound(7, 1), 4)

    def test_feasible_sat_and_unsat(self):
        # [[4,2,2]] exists; [[3,2,2]] does not. The race must decide both.
        self.assertEqual(feasible(4, 2, 2, timeout=60)[0], "sat")
        self.assertEqual(feasible(3, 2, 2, timeout=60)[0], "unsat")

    def test_saturating_codes_are_exact(self):
        # These reach the Singleton bound, so the maximum is exact with no
        # infeasibility proof needed.
        r = max_distance(4, 2, timeout=60)
        self.assertEqual((r.achievable, r.exact), (2, 2))
        r = max_distance(5, 1, timeout=60)
        self.assertEqual((r.achievable, r.exact), (3, 3))

    def test_infeasible_boundary_pins_distance(self):
        # [[6,2,2]] exists but [[6,2,3]] does not, so the maximum is exactly 2,
        # pinned by proving d=3 infeasible (the eager/cadical side of the race).
        r = max_distance(6, 2, timeout=90)
        self.assertEqual(r.achievable, 2)
        self.assertEqual(r.infeasible, 3)
        self.assertEqual(r.exact, 2)


if __name__ == "__main__":
    unittest.main()
