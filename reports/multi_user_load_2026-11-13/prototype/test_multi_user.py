"""Exercise extra-user selection and lossless aggregation at shared buses."""

import unittest

import numpy as np

from multi_user_selection import aggregate_sources, assign_sources, select_peak


class MultiUserTests(unittest.TestCase):
    def test_target_requires_more_sources_than_buses(self):
        curves = np.full((2, 33), .1)
        chosen, info = select_peak(curves, [f"user_{i}" for i in range(33)],
                                   min_sources=32, lower=3.25, target=3.3, upper=3.35,
                                   seconds=5)
        self.assertTrue(info["proved_optimal"])
        self.assertEqual(len(chosen), 33)
        ids = [f"source_{i:02d}" for i in chosen]
        assignment = assign_sources(ids)
        matrix = aggregate_sources({key: np.full(96, .1) for key in ids},
                                   {key: key for key in ids}, assignment)
        self.assertAlmostEqual(matrix[0, 1], .2)
        np.testing.assert_allclose(matrix.sum(axis=1), 3.3)
        self.assertEqual(int((matrix.sum(axis=0) > 0).sum()), 32)

    def test_shared_bus_preserves_distinct_time_shapes(self):
        a, b = np.arange(96, dtype=float), np.arange(96, dtype=float)[::-1]
        result = aggregate_sources({"a": a, "b": b}, {"a": "u1", "b": "u2"},
                                   {"a": 7, "b": 7})
        np.testing.assert_array_equal(result[:, 7], a + b)
        np.testing.assert_array_equal(result.sum(axis=1), a + b)
        self.assertEqual(result[:, 0].sum(), 0)

    def test_duplicate_user_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            aggregate_sources({"a": np.ones(96), "b": np.ones(96)},
                              {"a": "same", "b": "same"}, {"a": 1, "b": 1})

    def test_reused_source_or_missing_assignment_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "more than once"):
            assign_sources(["a", "a"], load_buses=1)
        with self.assertRaisesRegex(ValueError, "same sources"):
            aggregate_sources({"a": np.ones(96)}, {"a": "user"}, {})

    def test_peak_is_actual_coincident_power(self):
        chosen, info = select_peak(np.ones((2, 2)), ["a", "b"], min_sources=1,
                                   lower=3., target=3.5, upper=4., seconds=5)
        self.assertIsNone(chosen)
        self.assertEqual(info["status"], 2)


if __name__ == "__main__":
    unittest.main()
