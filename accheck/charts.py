"""Individuals and moving-range (I-MR) control chart for strength tests.

A control chart asks a different question from the acceptance rules: not "is the
concrete strong enough?" but "is the process behaving the way it has been?". A
supplier can pass acceptance while drifting toward failure, and the chart shows
the drift first.
"""
import numpy as np
import pandas as pd

# Constant that converts the average moving range of two consecutive values into
# an estimate of the standard deviation (d2 for subgroups of size 2).
D2 = 1.128
RUN_LENGTH = 8


def imr_chart(values):
    """Return (limits, table) for an individuals chart.

    limits: dict with the centre line, estimated sigma and the 3-sigma limits.
    table : one row per value with two signals:
        beyond_limits  - the value lies outside the 3-sigma limits;
        run_one_side   - this value completes a run of 8 in a row on one side of
                         the centre line, which indicates a shift in the process.
    Needs at least 2 values; with fewer than about 20 the limits are provisional.
    """
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        raise ValueError("A control chart needs at least two values.")
    centre = float(x.mean())
    sigma = float(np.abs(np.diff(x)).mean() / D2)
    ucl, lcl = centre + 3 * sigma, centre - 3 * sigma
    side = np.sign(x - centre)
    run = np.zeros(len(x), dtype=bool)
    count = 0
    for i, s in enumerate(side):
        count = count + 1 if i > 0 and s != 0 and s == side[i - 1] else (1 if s != 0 else 0)
        run[i] = count >= RUN_LENGTH
    table = pd.DataFrame({"value": x, "beyond_limits": (x > ucl) | (x < lcl), "run_one_side": run})
    limits = {"centre": centre, "sigma": sigma, "ucl": ucl, "lcl": lcl, "provisional": len(x) < 20}
    return limits, table
