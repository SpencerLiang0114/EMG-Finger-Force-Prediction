# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Evaluate the HySER session-1 FIR on unseen participants before and after calibration."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import linalg

from reproduce_random import (
    EMG_HZ, FINGERS, FORCE_HZ, HISTORY, TRIM, WINDOW, design_matrix, emg_features,
    force_targets, mvc_scales, pca_from_training, percent_mvc, read_volts, windowed_force,
)


TRAIN, VALIDATION, TEST = range(1, 15), range(15, 18), range(18, 21)
BUDGETS = (1, 5, 10, 25)
PENALTIES = (1, 10, 100, 1000)
SCORED = slice(TRIM + HISTORY - 1, -TRIM)


def read_trial(root, subject, trial, *, session=1):
    directory = root / "random_dataset" / f"subject{subject:02d}_session{session}"
    features = emg_features(read_volts(directory / f"random_preprocess_sample{trial}", EMG_HZ, 256))
    force = read_volts(directory / f"random_force_sample{trial}", FORCE_HZ, len(FINGERS))
    if len(features) * WINDOW * FORCE_HZ != len(force) * EMG_HZ:
        raise ValueError(f"Force and EMG lengths differ in {directory}, trial {trial}")
    return features, force


def truncated_fir(gram, cross):
    # The eigenvalues of X.T @ X are the squared singular values of X.
    values, axes = linalg.eigh(gram, overwrite_a=True)
    keep = values > 0.05**2 * values[-1]
    basis = axes[:, keep]
    return basis @ ((basis.T @ cross) / values[keep, None]), int(keep.sum())


def train_base(root):
    features, targets = [], []
    for subject in TRAIN:
        for trial in range(1, 6):
            emg, force = read_trial(root, subject, trial)
            features.append(emg)
            targets.append(windowed_force(force)[SCORED])
    pca = pca_from_training(features)
    width = HISTORY * pca[2].shape[1]
    gram = np.zeros((width, width))
    cross = np.zeros((width, len(FINGERS)))
    for emg, target in zip(features, targets, strict=True):
        design = design_matrix(emg, *pca)
        gram += design.T @ design
        cross += design.T @ target
    weights, rank = truncated_fir(gram, cross)
    observed = np.concatenate(targets)
    print(f"Fitted FIR on {len(observed)} training windows, retained rank {rank}/{width}.", flush=True)
    return pca, weights, observed.std(axis=0, ddof=1)


def calibration_target(raw_force, seconds, context=HISTORY):
    # Cut before the two-sided label filter and resampler so later labels cannot enter the fit.
    return windowed_force(raw_force[:seconds * FORCE_HZ])[context - 1:]


def calibration_prefix(features, raw_force, pca, weights, seconds):
    end = seconds * EMG_HZ // WINDOW
    prediction = design_matrix(features[:end], *pca, trim=0) @ weights
    return prediction, calibration_target(raw_force, seconds)


def held_out_data(root, subject, pca, weights):
    emg, force = read_trial(root, subject, 1)
    prefixes = {s: calibration_prefix(emg, force, pca, weights, s) for s in BUDGETS}
    trials = {}
    for trial in range(2, 6):
        emg, force = read_trial(root, subject, trial)
        trials[trial] = (design_matrix(emg, *pca) @ weights, windowed_force(force)[SCORED], force)
    return prefixes, trials


def fit_affine(predicted, actual, training_sd, penalty):
    # Scale volts by each finger's training SD so the offset and gain penalties are comparable.
    gain = np.ones(len(FINGERS))
    offset = np.zeros(len(FINGERS))
    for i, sd in enumerate(training_sd):
        design = np.column_stack((predicted[:, i] / sd, np.ones(len(predicted))))
        residual = (actual[:, i] - predicted[:, i]) / sd
        delta = np.linalg.solve(design.T @ design + penalty * np.eye(2), design.T @ residual)
        gain[i] += delta[0]
        offset[i] = sd * delta[1]
    return gain, offset


def validation_rmse(validation, training_sd, penalty):
    errors = []
    for prefixes, trials in validation.values():
        for predicted, actual in prefixes.values():
            gain, offset = fit_affine(predicted, actual, training_sd, penalty)
            for base, observed, _ in trials.values():
                errors.append(np.sqrt(np.mean((base * gain + offset - observed)**2, axis=0)))
    return float(np.mean(errors))


def metrics(prediction, actual):
    error = prediction - actual
    rmse = np.sqrt(np.mean(error**2, axis=0))
    mae = np.mean(np.abs(error), axis=0)
    r2 = 1 - np.sum(error**2, axis=0) / np.sum((actual - actual.mean(axis=0))**2, axis=0)
    return rmse, mae, r2


def trial_metrics(prediction, actual_v, actual_pct, scales):
    values = {}
    for unit, estimate, actual in (("v", prediction, actual_v),
                                   ("pct_mvc", percent_mvc(prediction, scales), actual_pct)):
        for key, vector in zip(("rmse", "mae", "r2"), metrics(estimate, actual), strict=True):
            values[f"{key}_{unit}"] = vector
    return values


def score_subject(root, split, subject, data, training_sd, penalty):
    prefixes, trials = data
    profiles = {0: (0, 1, 0)}
    for seconds, (predicted, actual) in prefixes.items():
        profiles[seconds] = (len(actual), *fit_affine(predicted, actual, training_sd, penalty))

    # Independent MVC recordings enter only here, when scoring the frozen predictions.
    scales = mvc_scales(root / "mvc_dataset" / f"subject{subject:02d}_session1")
    for trial, (base, actual_v, raw_force) in trials.items():
        actual_pct = force_targets(raw_force, scales)[SCORED]
        for seconds, (count, gain, offset) in profiles.items():
            prediction = base * gain + offset
            values = trial_metrics(prediction, actual_v, actual_pct, scales)
            for i, finger in enumerate(FINGERS):
                yield dict(split=split, subject=subject, session=1, test_trial=trial, finger=finger,
                           calibration_s=seconds, calibration_windows=count, test_windows=len(base),
                           penalty=penalty if seconds else "", **{key: vector[i] for key, vector in values.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--output", type=Path, default=Path("results/cross_user_fir.csv"))
    args = parser.parse_args()
    pca, weights, training_sd = train_base(args.data)
    validation = {s: held_out_data(args.data, s, pca, weights) for s in VALIDATION}
    scores = {p: validation_rmse(validation, training_sd, p) for p in PENALTIES}
    penalty = min(scores, key=scores.get)
    for p, score in scores.items():
        print(f"Validation RMSE for penalty {p}: {score:.8f} V")
    print(f"Selected penalty {penalty} for all budgets.", flush=True)

    rows = []
    for subject, data in validation.items():
        rows.extend(score_subject(args.data, "validation", subject, data, training_sd, penalty))
    for subject in TEST:
        data = held_out_data(args.data, subject, pca, weights)
        rows.extend(score_subject(args.data, "test", subject, data, training_sd, penalty))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for seconds in (0, *BUDGETS):
        test = [r for r in rows if r["split"] == "test" and r["calibration_s"] == seconds]
        print(f"{seconds:2d} s test RMSE: {np.mean([r['rmse_pct_mvc'] for r in test]):.4f} %MVC, "
              f"{np.mean([r['rmse_v'] for r in test]):.5f} V")


if __name__ == "__main__":
    main()
