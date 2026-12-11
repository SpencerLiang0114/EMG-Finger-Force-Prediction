# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Compare signed and direction-specific sparse force calibration with the same wearer readings."""

import argparse
from collections import defaultdict
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
from scipy import linalg

from cross_user_fir import SCORED, TEST, TRAIN, VALIDATION, trial_metrics
from evaluate_sparse_calibration import (PRIMARY_HZ, PRIMARY_SECONDS, fit_pairs, paired_comparison,
                                         select_priors, sparse_pairs, scheduled_measurements)
from evaluate_wearable import ALPHAS, BUDGETS, DATA, grouped_folds, load_session, select_decoder, time_updates
from force_signal import EMG_HZ, FINGERS, HISTORY, WINDOW
from reproduce_random import TRIM, force_targets, mvc_scales
from recording_io import write_measurements
from result_io import save_csv, save_npz
from sparse_calibration import CalibrationModel
from wearable_decoder import ELECTRODES, read_emg


OUTPUT = Path("results/directional_calibration")
STRENGTHS = (0.001, 0.01, 0.03, 0.1, 0.3, 1.0)
OPPOSITE_PENALTY = 4.0


def direction_penalties(electrodes, opposite, bands=3):
    """Each row covers the electrode features in time-band order, followed by the intercept."""
    on_flexor = np.array([name.split("-")[0] in ("FD", "FP") for name in electrodes])
    return np.array([np.r_[np.tile(np.where(preferred, 1.0, opposite), bands), 1.0]
                     for preferred in (on_flexor, ~on_flexor)])


def population_heads(base, training):
    x = np.concatenate([trial.scored_x for trials in training for trial in trials])
    observed = np.concatenate([trial.scored_v for trials in training for trial in trials])
    yield from fit_population_heads(base, x, observed, (("two_heads", 1.0), ("anatomical", OPPOSITE_PENALTY)), ALPHAS)


def fit_population_heads(base, x, observed, families, alphas):
    """Fit directional heads, using x as the working buffer for standardization."""
    x -= base.mean
    x /= base.scale
    directional = replace(base, directional=True)
    targets = directional.targets(observed)
    bias = targets.mean(axis=0)
    gram = x.T @ x / len(x)
    cross = x.T @ (targets - bias) / len(x)
    for method, opposite in families:
        masks = direction_penalties(base.electrodes, opposite, x.shape[1] // len(base.electrodes))
        precision = np.repeat([np.diag(mask) for mask in masks], len(FINGERS), axis=0)
        for alpha in alphas:
            weights = np.column_stack([
                linalg.solve(gram + alpha * np.diag(mask[:-1]), rhs, assume_a="pos")
                for mask, rhs in zip(masks, np.hsplit(cross, 2), strict=True)
            ])
            yield method, alpha, replace(directional, weights=weights, bias=bias), precision
            if method == "two_heads":
                # Linearity gives exactly the ordinary signed ridge head for the same population alpha.
                flex, ext = np.hsplit(weights, 2)
                flex_bias, ext_bias = np.split(bias, 2)
                signed = replace(base, weights=ext - flex, bias=ext_bias - flex_bias)
                yield "signed_ridge", alpha, signed, precision[:len(FINGERS)]


def signed_update(base, pairs, strength):
    """Control: start at the identical two-head prediction and fit one signed residual per finger."""
    x, volts = pairs
    zero = replace(base, weights=np.zeros((len(base.mean), len(FINGERS))), bias=np.zeros(len(FINGERS)),
                   penalty=len(x) * strength, directional=False)
    correction = zero.calibrated(x, volts - base.predict(x))
    return lambda features: base.predict(features) + correction.predict(features)


def validation_error(supports, validation, fit):
    errors = []
    for pairs, trials in zip(supports, validation, strict=True):
        predict = fit(pairs)
        for trial in trials[1:]:
            errors.append(np.sqrt(np.mean((predict(trial.scored_x) - trial.scored_v)**2, axis=0)))
    return float(np.mean(errors))


def select_models(training, validation):
    base, _ = select_decoder(training, validation, ELECTRODES)
    legacy, winner, _ = select_priors(base, training, validation)
    supports = [sparse_pairs(trials[0], PRIMARY_SECONDS, PRIMARY_HZ) for trials in validation]
    best, grid = {}, []
    for method, alpha, pop, precision in population_heads(base, training):
        for strength in STRENGTHS:
            model = CalibrationModel(pop, precision, strength)
            error = validation_error(supports, validation, lambda pairs: fit_pairs(model, pairs).predict)
            row = dict(method=method, population_alpha=alpha, strength=strength, validation_rmse_v=error)
            grid.append(row)
            if method not in best or error < best[method][0]["validation_rmse_v"]:
                best[method] = row, model

    selected, anatomical = best["anatomical"]
    residual_choices = []
    for strength in STRENGTHS:
        error = validation_error(supports, validation, lambda pairs: signed_update(anatomical.base, pairs, strength))
        residual_choices.append(dict(method="signed_update", population_alpha=selected["population_alpha"],
                                     strength=strength, validation_rmse_v=error))
    grid.extend(residual_choices)
    residual = min(residual_choices, key=lambda r: r["validation_rmse_v"])
    winners = {method: row for method, (row, _) in best.items()}
    winners["signed_update"] = residual
    for row in grid:
        row["selected"] = row is winners[row["method"]]
    models = {method: model for method, (_, model) in best.items()}
    models["legacy_sparse"] = legacy[winner]
    # Use the number of usable pairs in the 25-second schedule as the minimum prior weight.
    models["prior_floor"] = replace(anatomical, min_prior_pairs=len(supports[0][0]))
    return models, residual["strength"], grid


def score_session(trials, scales, models, residual_strength):
    anatomical = models["anatomical"].base
    profiles = [("legacy_population", 0, 0, models["legacy_sparse"].base.predict),
                ("directional_population", 0, 0, anatomical.predict)]
    for seconds in BUDGETS:
        pairs = sparse_pairs(trials[0], seconds, PRIMARY_HZ)
        profiles.extend((name, seconds, len(pairs[1]), fit_pairs(model, pairs).predict)
                        for name, model in models.items())
        profiles.append(("signed_update", seconds, len(pairs[1]), signed_update(anatomical, pairs, residual_strength)))
    for trial_id, trial in enumerate(trials[1:], 2):
        target_pct = force_targets(trial.force, scales)[SCORED]
        for method, seconds, used, predict in profiles:
            prediction = predict(trial.scored_x)
            metrics = trial_metrics(prediction, trial.scored_v, target_pct, scales)
            for f, finger in enumerate(FINGERS):
                yield dict(test_trial=trial_id, finger=finger, method=method, calibration_s=seconds,
                           force_readings=seconds * PRIMARY_HZ, fitted_pairs=used, test_windows=len(prediction),
                           **{key: values[f] for key, values in metrics.items()})


def paired_results(rows):
    cells = defaultdict(dict)
    for row in rows:
        if row["protocol"] == "grouped":
            key = row["subject"], row["test_trial"], row["finger"]
            cell = cells[row["session"], row["calibration_s"], row["method"]]
            if key in cell:
                raise ValueError(f"Duplicate paired observation {key}")
            cell[key] = row["rmse_pct_mvc"]
    draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
    comparisons = [(method, "anatomical") for method in
                   ("legacy_sparse", "signed_ridge", "signed_update", "two_heads", "directional_population")]
    comparisons.extend([("anatomical", "prior_floor"), ("directional_population", "prior_floor")])
    for day in (1, 2):
        for seconds in BUDGETS:
            for reference, candidate in comparisons:
                budget = 0 if reference == "directional_population" else seconds
                effect = paired_comparison(cells[day, budget, reference], cells[day, seconds, candidate], draws)
                yield dict(session=day, calibration_s=seconds, reference=reference, candidate=candidate, **effect)


def save_replay(path, trials, scales, directory, query_trial=2):
    support, query = trials[0], trials[query_trial - 1]
    support_ends = (np.arange(len(support.features)) + HISTORY) * WINDOW
    query_ends = (np.arange(len(query.features)) + HISTORY) * WINDOW
    preview_electrodes = ("FD-3-3", "ED-3-3")
    raw_preview = read_emg(directory, query_trial, preview_electrodes)
    save_npz(path, support_ends=support_ends, support_x=support.features,
             time_s=query_ends[TRIM:-TRIM] / EMG_HZ, query_x=query.scored_x,
             measured_pct_mvc=force_targets(query.force, scales)[SCORED], mvc_scales=scales,
             preview_electrodes=preview_electrodes, raw_preview_v=raw_preview.astype("<f4"))


def save_demo_day(output, data, trials, day):
    session = f"subject20_session{day}"
    save_replay(output / f"subject20_s{day}_t5_replay.npz", trials,
                mvc_scales(data / "mvc_dataset" / session), data / "random_dataset" / session, query_trial=5)
    write_measurements(output / f"subject20_s{day}_t1_5hz.csv",
                       *scheduled_measurements(trials[0].force, PRIMARY_SECONDS, PRIMARY_HZ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    @cache
    def session(subject, day):
        return load_session(args.data, subject, day, ELECTRODES)

    folds = [("reference", 0, TRAIN, VALIDATION, TEST)]
    folds.extend(("grouped", i, *fold) for i, fold in enumerate(grouped_folds(), 1))
    fitted, selections = [], []
    for protocol, fold, train, valid, test in folds:
        tag = dict(protocol=protocol, fold=fold)
        models, residual, grid = select_models([session(s, 1) for s in train], [session(s, 1) for s in valid])
        fitted.append((tag, test, models, residual))
        for row in grid:
            selections.append(dict(**tag, train=" ".join(map(str, train)), validation=" ".join(map(str, valid)),
                                   test=" ".join(map(str, test)), **row))
        print(f"Selected {protocol} fold {fold} from day-one validation participants {list(valid)}.", flush=True)

    save_csv(args.output / "selections.csv", selections)
    reference = fitted[0][2]["prior_floor"]
    reference.save(args.output / "calibrator.npz")
    scores = []
    for tag, test, models, residual in fitted:
        for subject in test:
            for day in (1, 2):
                scales = mvc_scales(args.data / "mvc_dataset" / f"subject{subject:02d}_session{day}")
                scores.extend(dict(**tag, subject=subject, session=day, **row)
                              for row in score_session(session(subject, day), scales, models, residual))
    effects = list(paired_results(scores))
    save_csv(args.output / "scores.csv", scores)
    save_csv(args.output / "paired.csv", effects)
    example = session(18, 1)
    save_replay(args.output / "replay.npz", example, mvc_scales(args.data / "mvc_dataset/subject18_session1"),
                args.data / "random_dataset/subject18_session1")
    for day in (1, 2):
        save_demo_day(args.output, args.data, session(20, day), day)
    pairs = sparse_pairs(example[0], PRIMARY_SECONDS, PRIMARY_HZ)
    timings = []
    for name in ("legacy_sparse", "anatomical"):
        profile = fit_pairs(fitted[0][2][name], pairs)
        timings.append(dict(method=name, **time_updates(args.data, profile)))
    save_csv(args.output / "latency.csv", timings)
    for row in effects:
        if (row["calibration_s"], row["reference"], row["candidate"]) in (
                (5, "anatomical", "prior_floor"), (PRIMARY_SECONDS, "legacy_sparse", "anatomical")):
            print(f"Day {row['session']}, {row['calibration_s']} s, {row['reference']} vs {row['candidate']}: "
                  f"{row['reference_rmse_pct_mvc']:.3f} -> {row['candidate_rmse_pct_mvc']:.3f}% MVC, "
                  f"paired change {row['delta_points']:+.3f} [{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}]")


if __name__ == "__main__":
    main()
