"""Tests for data loading and the strength model. Run with:  python -m unittest discover tests"""
import unittest

import numpy as np

from accheck.data import FEATURES, TARGET, load_training_data, out_of_range
from accheck.model import StrengthModel, mix_groups


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_training_data()

    def test_dataset_has_expected_shape(self):
        self.assertEqual(len(self.df), 1030)
        self.assertEqual(list(self.df.columns), FEATURES + [TARGET])

    def test_same_mix_at_different_ages_shares_a_group(self):
        self.assertEqual(len(np.unique(mix_groups(self.df))), 427)

    def test_out_of_range_is_flagged(self):
        inside = self.df[FEATURES].median().to_frame().T
        outside = inside.copy()
        outside["slag"] = self.df["slag"].max() + 50
        self.assertEqual(out_of_range(inside, self.df), [""])
        self.assertEqual(out_of_range(outside, self.df), ["slag"])


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_training_data()
        cls.model = StrengthModel(calibration_folds=3).fit(cls.df)

    def test_band_is_ordered_and_widened(self):
        p = self.model.predict(self.df.head(50))
        self.assertTrue((p["q10"] <= p["q50"]).all())
        self.assertTrue((p["q50"] <= p["q90"]).all())
        self.assertGreater(self.model.band_widening_mpa, 0)

    def test_expected_range_rises_from_7_to_28_days(self):
        mix = self.df[FEATURES].median().to_frame().T
        young, old = mix.copy(), mix.copy()
        young["age_days"], old["age_days"] = 7, 28
        self.assertLess(self.model.predict(young)["q10"].iloc[0], self.model.predict(old)["q10"].iloc[0])


if __name__ == "__main__":
    unittest.main()
