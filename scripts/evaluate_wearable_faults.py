# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Audit calibration regressions and replay a one-column shift and each single-electrode loss."""

import argparse
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

from cross_user_fir import SCORED
from evaluate_sparse_calibration import PRIMARY_HZ, sparse_pairs
from evaluate_wearable import DATA, grouped_folds, load_session
from force_signal import FINGERS
from reproduce_random import force_targets, mvc_scales, percent_mvc
from result_io import save_csv
from wearable_decoder import ELECTRODES
from wearable_experiments import RESULTS, calibrated, fixed_model, frozen_settings


SHIFTED = tuple(f"{grid}-{row}-{int(col) + 1}" for grid, row, col in (name.split("-") for name in ELECTRODES))


def disconnect(trial, site):
    features = trial.features.copy()
    # All three RMS bands from a continuously flat, zero-volt channel are zero.
    features[:, site::len(ELECTRODES)] = 0
    return trial._replace(features=features)


def errors(profile, trials, actual_pct, scales):
    volts = np.stack([profile.predict(t.scored_x) for t in trials[1:]])
    actual_v = np.stack([t.scored_v for t in trials[1:]])
    squared = (percent_mvc(volts, scales) - actual_pct)**2
    # Average the four trial RMSEs, following the clean wearable benchmark.
    rmse_pct = np.sqrt(squared.mean(axis=1)).mean(axis=0)
    rmse_v = np.sqrt(((volts - actual_v)**2).mean(axis=1)).mean(axis=0)
    return rmse_pct, rmse_v, squared


def audit_person(model, trials, actual_pct, scales, tag):
    before, before_v, base_squared = errors(model.base, trials, actual_pct, scales)
    for seconds in (5, 25):
        profile = calibrated(model, trials[0], seconds)
        _, support = sparse_pairs(trials[0], seconds, PRIMARY_HZ)
        after, after_v, fitted_squared = errors(profile, trials, actual_pct, scales)
        for f, finger in enumerate(FINGERS):
            directional = {}
            for name, mask in (("flexion", actual_pct[:, :, f] < 0), ("extension", actual_pct[:, :, f] > 0)):
                directional[f"{name}_windows"] = int(mask.sum())
                for kind, squared in (("before", base_squared), ("after", fitted_squared)):
                    directional[f"{kind}_{name}_rmse_pct_mvc"] = (np.sqrt(squared[:, :, f][mask].mean())
                                                                   if mask.any() else np.nan)
            yield dict(**tag, finger=finger, calibration_s=seconds, before_pct_mvc=before[f],
                       after_pct_mvc=after[f], delta_points=after[f] - before[f],
                       before_mv=1000 * before_v[f], after_mv=1000 * after_v[f],
                       delta_mv=1000 * (after_v[f] - before_v[f]), flexion_mvc_mv=1000 * scales[0, f],
                       extension_mvc_mv=1000 * scales[1, f], support_min_mv=1000 * support[:, f].min(),
                       support_max_mv=1000 * support[:, f].max(), **directional)


def fault_effects(rows):
    cells = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        cell = cells[r["session"], r["condition"], r["profile"], r["training"]][r["subject"]]
        key = r["site"], r["finger"]
        if key in cell:
            raise ValueError(f"Duplicate fault score for {key}")
        cell[key] = r["rmse_pct_mvc"]
    draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
    for (day, condition, profile, training), clean in cells.items():
        if training != "clean":
            continue
        masked = cells[day, condition, profile, "masked"]
        expected = {(site, f) for site in (ELECTRODES if condition == "missing" else ("",)) for f in FINGERS}
        if any(set(g[p]) != expected for g in (clean, masked) for p in range(1, 21)):
            raise ValueError("Incomplete paired electrode comparison")
        a, b = [np.array([np.mean(list(g[p].values())) for p in range(1, 21)]) for g in (clean, masked)]
        delta = b - a
        lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        yield dict(session=day, condition=condition, profile=profile, participants=20,
                   clean_training_rmse_pct_mvc=a.mean(), masked_training_rmse_pct_mvc=b.mean(),
                   delta_points=delta.mean(), ci95_low=lo, ci95_high=hi, improved=int((delta < 0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=RESULTS / "wearable_faults")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    @cache
    def clean(person, day):
        return load_session(args.data, person, day, ELECTRODES)

    def conditions(person, day, trials):
        yield "clean", "", trials
        yield "shift", "", load_session(args.data, person, day, SHIFTED)
        for i, site in enumerate(ELECTRODES):
            yield "missing", site, [disconnect(t, i) for t in trials]

    scores, regressions = [], []
    for fold, split in enumerate(grouped_folds(), 1):
        train, _, test = split
        training = [clean(person, 1) for person in train]
        settings = frozen_settings(fold, split)
        models = {name: fixed_model(training, settings, masking=name == "masked") for name in ("clean", "masked")}
        for person in test:
            carried = {}
            for day in (1, 2):
                trials = clean(person, day)
                scales = mvc_scales(args.data / "mvc_dataset" / f"subject{person:02d}_session{day}")
                actual = np.stack([force_targets(t.force, scales)[SCORED] for t in trials[1:]])
                tag = dict(fold=fold, subject=person, session=day)
                regressions.extend(audit_person(models["clean"], trials, actual, scales, tag))
                same_day = {name: calibrated(model, trials[0], 25) for name, model in models.items()}
                if day == 1:
                    carried = same_day
                for condition, site, affected in conditions(person, day, trials):
                    for name, model in models.items():
                        fresh = same_day[name] if condition == "clean" else calibrated(model, affected[0], 25)
                        profiles = {"population": model.base, "fresh": fresh}
                        if condition != "clean":
                            profiles["fault_after_fit"] = same_day[name]
                        if day == 2:
                            profiles["carried_day1"] = carried[name]
                        for kind, profile in profiles.items():
                            pct, volts, _ = errors(profile, affected, actual, scales)
                            for f, finger in enumerate(FINGERS):
                                scores.append(dict(**tag, condition=condition, site=site, profile=kind,
                                                   training=name, finger=finger, test_trials=4,
                                                   rmse_pct_mvc=pct[f], rmse_v=volts[f]))
        print(f"Scored clean and perturbed recordings for fold {fold}.", flush=True)
    save_csv(args.output / "regressions.csv", regressions)
    save_csv(args.output / "scores.csv", scores)
    save_csv(args.output / "paired.csv", list(fault_effects(scores)))


if __name__ == "__main__":
    main()
