"""Tests for the sampling and acceptance rules and the control chart.

Run with:  python -m unittest discover tests
"""
import unittest

import numpy as np

from accheck.acceptance import accepted, required_tests, single_test_limit, strength_acceptance
from accheck.charts import imr_chart

CRIT = {
    "volume_per_test_m3": 110, "area_per_test_m2": 460, "tests_per_day": 1, "minimum_tests": 5,
    "running_average_count": 3, "single_test_shortfall_mpa": 3.5,
    "high_strength_threshold_mpa": 35, "high_strength_shortfall_fraction": 0.10,
}


class Sampling(unittest.TestCase):
    def test_volume_governs_a_large_pour(self):
        r = required_tests(600, 0, 4, CRIT)
        self.assertEqual(r["by_volume"], 6)   # 600 / 110 = 5.45, rounded up
        self.assertEqual(r["required"], 6)

    def test_days_govern_a_slow_small_pour(self):
        self.assertEqual(required_tests(200, 0, 9, CRIT)["required"], 9)

    def test_area_governs_a_thin_slab(self):
        self.assertEqual(required_tests(100, 5000, 2, CRIT)["required"], 11)   # 5000 / 460 = 10.9

    def test_overall_minimum_applies(self):
        self.assertEqual(required_tests(50, 0, 1, CRIT)["required"], 5)

    def test_negative_input_is_rejected(self):
        with self.assertRaises(ValueError):
            required_tests(-1, 0, 1, CRIT)


class Acceptance(unittest.TestCase):
    def test_single_test_limit(self):
        self.assertAlmostEqual(single_test_limit(30, CRIT), 26.5)
        self.assertAlmostEqual(single_test_limit(35, CRIT), 31.5)
        self.assertAlmostEqual(single_test_limit(50, CRIT), 45.0)   # 10% below f'c above the threshold

    def test_all_good_results_are_accepted(self):
        self.assertTrue(accepted(strength_acceptance([33, 34, 32, 35, 31], 30, CRIT)))

    def test_low_running_average_fails_even_if_no_single_test_is_too_low(self):
        t = strength_acceptance([33, 29, 29, 29, 34], 30, CRIT)
        self.assertTrue(t["single_ok"].all())
        self.assertFalse(t["avg_ok"].all())
        self.assertFalse(accepted(t))

    def test_one_very_low_test_fails(self):
        t = strength_acceptance([40, 40, 26.0, 40], 30, CRIT)
        self.assertFalse(t["single_ok"].iloc[2])
        self.assertFalse(accepted(t))

    def test_running_average_is_empty_until_three_tests(self):
        t = strength_acceptance([31, 32, 33], 30, CRIT)
        self.assertTrue(np.isnan(t["running_avg_mpa"].iloc[1]))
        self.assertAlmostEqual(t["running_avg_mpa"].iloc[2], 32.0)


class ControlChart(unittest.TestCase):
    def test_limits_from_moving_range(self):
        limits, _ = imr_chart([30, 32, 30, 32, 30, 32])
        self.assertAlmostEqual(limits["centre"], 31.0)
        self.assertAlmostEqual(limits["sigma"], 2 / 1.128)
        self.assertTrue(limits["provisional"])

    def test_outlier_is_signalled(self):
        steady = [30, 30.5, 29.5, 30.2, 29.8, 30.1, 29.9, 30.3, 29.7, 30.0] * 2
        _, table = imr_chart(steady + [45])
        self.assertTrue(table["beyond_limits"].iloc[-1])
        self.assertFalse(table["beyond_limits"].iloc[:-1].any())

    def test_run_of_eight_on_one_side_is_signalled(self):
        values = [34, 35, 34, 35, 34, 35, 34, 35] + [29, 28, 29, 28, 29, 28, 29, 28]
        _, table = imr_chart(values)
        self.assertTrue(table["run_one_side"].iloc[7])
        self.assertTrue(table["run_one_side"].iloc[-1])
        self.assertFalse(table["run_one_side"].iloc[:7].any())

    def test_needs_two_values(self):
        with self.assertRaises(ValueError):
            imr_chart([30])


if __name__ == "__main__":
    unittest.main()
