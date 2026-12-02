"""Command-line interface.

    python -m accheck.cli train
    python -m accheck.cli plan --volume 600 --days 4
    python -m accheck.cli check examples/pour_tests.csv --mix examples/mix.csv --fc 30
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from . import __version__
from .acceptance import accepted, load_criteria, required_tests, strength_acceptance
from .charts import imr_chart
from .data import COMPONENTS, DEFAULT_DATA, FEATURES, TARGET, load_training_data, out_of_range
from .model import StrengthModel, cross_validate, mix_groups

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "results" / "strength_model.joblib"
METRICS_PATH = ROOT / "results" / "model_metrics.json"
CRITERIA_PATH = ROOT / "config" / "criteria.yaml"
SHORTFALLS = (0.0, 0.10, 0.20, 0.30)


def detection_rates(df, folds=5):
    """How often the model check flags a result as lower than expected.

    Every mix is predicted by a model that never saw it. The real result is then
    reduced by a set fraction to imitate a weak batch, and we count how often the
    reduced value falls below the lower edge of the band. A reduction of zero gives
    the false-alarm rate on normal results.
    """
    y, low = [], []
    for train_idx, test_idx in GroupKFold(n_splits=folds).split(df, groups=mix_groups(df)):
        p = StrengthModel().fit(df.iloc[train_idx]).predict(df.iloc[test_idx])
        y.append(df.iloc[test_idx][TARGET].to_numpy()); low.append(p["q10"].to_numpy())
    y, low = np.concatenate(y), np.concatenate(low)
    return {f"{int(s * 100)}%": float(np.mean(y * (1 - s) < low)) for s in SHORTFALLS}


def cmd_train(args):
    df = load_training_data(args.data)
    metrics = cross_validate(df, folds=args.folds)
    metrics["flag_rate_by_strength_shortfall"] = detection_rates(df, folds=args.folds)
    model = StrengthModel().fit(df)
    model.save(MODEL_PATH)
    metrics["band_widening_mpa"] = round(model.band_widening_mpa, 3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Trained on {len(df)} results ({metrics['distinct_mixes']} distinct mixes)")
    print(f"{args.folds}-fold check on unseen mixes: R2 = {metrics['r2']:.3f}, MAE = {metrics['mae_mpa']:.2f} MPa")
    print(f"Real results inside the 10-90% band: {metrics['band_coverage']:.1%} (target 80%)")
    print("Share of results flagged 'lower than expected' when strength is reduced by:")
    for k, v in metrics["flag_rate_by_strength_shortfall"].items():
        print(f"   {k:>4}: {v:.1%}")


def cmd_plan(args):
    crit = load_criteria(args.criteria)
    r = required_tests(args.volume, args.area, args.days, crit)
    print(f"Concrete placed: {args.volume} m3, {args.area} m2 of slab or wall surface, {args.days} day(s)")
    print(f"  one test per {crit['volume_per_test_m3']} m3      -> {r['by_volume']}")
    print(f"  one test per {crit['area_per_test_m2']} m2      -> {r['by_area']}")
    print(f"  {crit['tests_per_day']} per day of placement  -> {r['by_day']}")
    print(f"  overall minimum          -> {r['overall_minimum']}")
    print(f"Minimum strength tests required: {r['required']}")


def cmd_check(args):
    crit = load_criteria(args.criteria)
    tests = pd.read_csv(args.tests, comment="#")
    for col in ("test_id", "age_days", "strength_mpa"):
        if col not in tests.columns:
            raise SystemExit(f"Test file needs a '{col}' column.")
    tests = tests.reset_index(drop=True)

    # 1. Acceptance rules and control chart, on tests at the acceptance age only.
    at_age = tests[tests["age_days"] == args.age].copy()
    if at_age.empty:
        raise SystemExit(f"No tests at the acceptance age of {args.age} days.")
    acc = strength_acceptance(at_age["strength_mpa"], args.fc, crit)
    acc.index = at_age.index
    report = tests.copy()
    for col in ("running_avg_mpa", "avg_ok", "single_ok"):
        report[col] = acc[col]
    if len(at_age) >= 2:
        limits, chart = imr_chart(at_age["strength_mpa"])
        chart.index = at_age.index
        report["chart_signal"] = (chart["beyond_limits"] | chart["run_one_side"])
    else:
        limits = None

    # 2. Model check: is each result in the range expected for this mix at this age?
    model_note = "not run (no --mix given)"
    if args.mix:
        if not MODEL_PATH.exists():
            raise SystemExit("No trained model found. Run:  python -m accheck.cli train")
        mix = pd.read_csv(args.mix, comment="#").iloc[[0]][COMPONENTS].astype(float)
        X = pd.concat([mix] * len(tests), ignore_index=True)
        X["age_days"] = tests["age_days"].astype(float).to_numpy()
        pred = StrengthModel.load(MODEL_PATH).predict(X[FEATURES])
        report["expected_low_mpa"] = pred["q10"].round(1)
        report["expected_high_mpa"] = pred["q90"].round(1)
        report["vs_model"] = np.where(tests["strength_mpa"] < pred["q10"], "LOW",
                                      np.where(tests["strength_mpa"] > pred["q90"], "HIGH", "ok"))
        outside = out_of_range(X.iloc[[0]], load_training_data(args.data))[0]
        model_note = "ok" if not outside else f"UNRELIABLE: mix is outside the training data for {outside}"

    pd.set_option("display.width", 200)
    print(f"Specified strength: {args.fc} MPa at {args.age} days   Tests at that age: {len(at_age)}")
    print(report.round(2).to_string(index=False, na_rep="-"))
    print()
    ok = accepted(acc)
    print(f"Running average of {crit['running_average_count']} tests >= {args.fc} MPa: "
          f"{'met' if acc['avg_ok'].all() else 'NOT MET'}")
    print(f"No single test below {acc['single_limit_mpa'].iloc[0]:.1f} MPa: {'met' if acc['single_ok'].all() else 'NOT MET'}")
    print(f"Strength acceptance: {'MET' if ok else 'NOT MET - investigate'}")
    if limits:
        signals = int(report["chart_signal"].fillna(False).sum())
        prov = " (provisional: fewer than 20 tests)" if limits["provisional"] else ""
        print(f"Control chart{prov}: centre {limits['centre']:.1f} MPa, limits {limits['lcl']:.1f} to {limits['ucl']:.1f} MPa, signals: {signals}")
    if args.mix:
        low = int((report["vs_model"] == "LOW").sum())
        print(f"Model check: {model_note}; results lower than expected for this mix: {low}")
    if args.out:
        report.to_csv(args.out, index=False)
        print(f"\nSaved to {args.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="accheck", description="Check concrete strength tests against acceptance rules, a control chart and a strength model.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train the strength model and measure how well it flags weak results")
    t.add_argument("--data", default=str(DEFAULT_DATA))
    t.add_argument("--folds", type=int, default=5)
    t.set_defaults(func=cmd_train)

    s = sub.add_parser("plan", help="minimum number of strength tests for a placement")
    s.add_argument("--volume", type=float, default=0.0, help="concrete placed, m3")
    s.add_argument("--area", type=float, default=0.0, help="slab or wall surface, m2")
    s.add_argument("--days", type=int, default=1, help="days on which this class of concrete is placed")
    s.add_argument("--criteria", default=str(CRITERIA_PATH))
    s.set_defaults(func=cmd_plan)

    c = sub.add_parser("check", help="check a set of strength test results")
    c.add_argument("tests", help="CSV with columns test_id, age_days, strength_mpa, in the order tested")
    c.add_argument("--fc", type=float, required=True, help="specified compressive strength, MPa")
    c.add_argument("--age", type=float, default=28, help="acceptance age in days")
    c.add_argument("--mix", help="CSV with one row giving the mix proportions (kg per m3); enables the model check")
    c.add_argument("--criteria", default=str(CRITERIA_PATH))
    c.add_argument("--data", default=str(DEFAULT_DATA))
    c.add_argument("--out", help="save the report to this CSV file")
    c.set_defaults(func=cmd_check)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
