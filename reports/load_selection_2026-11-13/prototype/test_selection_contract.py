"""Check the data-selection constraints that can silently change the study."""

import unittest

import numpy as np

import search_loads as selection
import select_real_loads as source


class SelectionContract(unittest.TestCase):
    def test_non_train_access_is_refused(self):
        with self.assertRaisesRegex(ValueError, "outside train"):
            source.require_train("held-out", {"train-day"})

    def test_peak_witness_refuses_fictitious_target(self):
        chosen, result = selection.solve_selection(
            np.array([[1., 1.], [1., 1.]]), ["a", "b"],
            count=1, lower=3., target=3.5, upper=4., seconds=5)
        self.assertIsNone(chosen)
        self.assertEqual(result["status"], 2)

    def test_coincident_peak_and_user_exclusivity(self):
        curves = np.array([[2., 0., 1.], [0., 2., 1.]])
        chosen, result = selection.solve_selection(
            curves, ["same", "same", "other"], count=2,
            lower=2.5, target=3., upper=3.1, seconds=5)
        self.assertEqual(len(chosen), 2)
        self.assertEqual(result["peak_mw"], 3.)
        self.assertNotEqual(set(chosen), {0, 1})
        self.assertEqual(curves[:, chosen].sum(axis=1).max(), 3.)

    def test_one_user_cannot_supply_two_bus_sources(self):
        chosen, result = selection.solve_selection(
            np.ones((2, 2)), ["same", "same"], seconds=5,
            target=3., lower=0., upper=4.)
        self.assertEqual(len(chosen), 1)
        self.assertTrue(result["proved_optimal"])


if __name__ == "__main__":
    unittest.main()
