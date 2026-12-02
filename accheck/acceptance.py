"""Sampling frequency and strength acceptance rules.

The rules follow the pattern of ACI 318 (SI edition): a minimum testing frequency,
a running average of three consecutive strength tests, and a lower limit for any
single test. The numbers are read from config/criteria.yaml so that they can be
set to the edition and project specification that actually govern.

A "strength test" here means the average of the companion cylinders made from one
sample, which is how the code defines it. Enter one value per test, not per cylinder.
"""
import math

import numpy as np
import pandas as pd
import yaml


def load_criteria(path):
    with open(path, encoding="utf-8") as fh:
        crit = yaml.safe_load(fh)
    for key in ("volume_per_test_m3", "area_per_test_m2", "tests_per_day", "minimum_tests",
                "running_average_count", "single_test_shortfall_mpa", "high_strength_threshold_mpa",
                "high_strength_shortfall_fraction"):
        if key not in crit:
            raise ValueError(f"criteria file is missing '{key}'")
    return crit


def required_tests(volume_m3, area_m2, days, crit):
    """Minimum number of strength tests for a class of concrete.

    The largest of: one per so many cubic metres, one per so many square metres of
    slab or wall surface, the daily minimum, and an overall minimum.
    """
    if min(volume_m3, area_m2, days) < 0:
        raise ValueError("volume, area and days cannot be negative")
    by_volume = math.ceil(volume_m3 / crit["volume_per_test_m3"]) if volume_m3 else 0
    by_area = math.ceil(area_m2 / crit["area_per_test_m2"]) if area_m2 else 0
    by_day = int(days) * int(crit["tests_per_day"])
    floor = int(crit["minimum_tests"])
    return {"by_volume": by_volume, "by_area": by_area, "by_day": by_day, "overall_minimum": floor,
            "required": max(by_volume, by_area, by_day, floor)}


def single_test_limit(fc, crit):
    """Lowest value any single strength test may have for specified strength fc (MPa)."""
    if fc <= crit["high_strength_threshold_mpa"]:
        return fc - crit["single_test_shortfall_mpa"]
    return fc * (1 - crit["high_strength_shortfall_fraction"])


def strength_acceptance(strengths, fc, crit):
    """Apply the two strength criteria to tests listed in the order they were made.

    Returns a DataFrame with, for each test, the running average of the last
    `running_average_count` tests and whether each criterion is met. The running
    average is empty until enough tests exist.
    """
    s = pd.Series(np.asarray(strengths, dtype=float))
    n = int(crit["running_average_count"])
    limit = single_test_limit(fc, crit)
    out = pd.DataFrame({"strength_mpa": s})
    out["running_avg_mpa"] = s.rolling(n).mean()
    out["avg_ok"] = out["running_avg_mpa"].isna() | (out["running_avg_mpa"] >= fc)
    out["single_limit_mpa"] = limit
    out["single_ok"] = s >= limit
    return out


def accepted(table):
    """True when every running average and every single test meets its criterion."""
    return bool(table["avg_ok"].all() and table["single_ok"].all())
