# Method

## 1. Sampling plan

For one class of concrete, with `V` m³ placed, `A` m² of slab or wall surface and `D` days of placement:

```
required tests = max( ceil(V / volume_per_test),
                      ceil(A / area_per_test),
                      D × tests_per_day,
                      minimum_tests )
```

The four parameters are in `config/criteria.yaml`.

## 2. Strength acceptance

With specified strength `f'c` and tests taken in order:

1. Every arithmetic average of three consecutive strength tests must be at least `f'c`.
2. No single strength test may be lower than `f'c − 3.5 MPa` when `f'c ≤ 35 MPa`, or lower than `0.90 f'c` when `f'c > 35 MPa`.

Concrete is reported as meeting the strength criteria only when both hold for every test. Only tests at the acceptance age (28 days by default) are used.

## 3. Control chart

An individuals and moving-range chart is built from the tests at the acceptance age:

```
centre = mean of the results
sigma  = (mean absolute difference between consecutive results) / 1.128
limits = centre ± 3 sigma
```

Two signals are reported: a result outside the limits, and a result that completes eight in a row on the same side of the centre line. The chart is about the stability of the supply, not about `f'c`: a supply can be stable and too weak, or strong enough and drifting.

## 4. Model check

The same strength model as the Sustainable Materials Selector is used: three `HistGradientBoostingRegressor` models with quantile loss (10th, 50th, 90th percentiles) on eight inputs (seven ingredient amounts and age), with the 10–90% band widened by conformalized quantile regression so that about 80% of real results for unseen mixes fall inside it.

For each test, the band is computed for the supplied mix at the test's age. A result below the band is marked LOW, above it HIGH. If any ingredient amount lies outside the range of the training data the check is reported as unreliable.

## 5. How the detection rates were measured

1. Split the 427 distinct mixes into five groups.
2. For each group, train on the other four and predict the band for every result in the held-out group.
3. Multiply each real held-out result by `(1 − s)` for `s` = 0, 0.10, 0.20, 0.30 and count how often it falls below the lower edge of its band.

With `s = 0` this is the false-alarm rate on normal laboratory results (5%). The other values imitate a uniformly weak batch. This is a simulation on laboratory data; it does not show how the check performs on field results.
