# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Compare cross-user force predictors on the session-1 HySER benchmark."""

import argparse
import csv
from copy import deepcopy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import linalg
import torch

from cross_user_fir import (
    BUDGETS, PENALTIES, SCORED, TEST, TRAIN, VALIDATION, calibration_target, read_trial,
    score_subject, truncated_fir, validation_rmse,
)
from reproduce_random import (
    EMG_HZ, FINGERS, HISTORY, TRIM, WINDOW, emg_features, pca_from_training, read_volts,
    windowed_force,
)
from sequence_models import SEQUENCE_MODELS, fit_sequence, predict_volts


MODELS = ("fir", "ridge", "mamba", "transformer")
SEEDS = (17, 29, 43)
RIDGE_ALPHAS = (0.1, 1, 10, 100, 1000)


def read_split(root, subjects):
    return {(s, t): read_trial(root, s, t) for s in subjects for t in range(1, 6)}


def project(trials, pca):
    mean, sd, axes = pca
    axes = np.ascontiguousarray(axes)
    return {key: (((emg - mean) / sd) @ axes, force) for key, (emg, force) in trials.items()}


def histories(tokens, trim=TRIM, context=HISTORY):
    """One trial, with each history ordered from oldest to current."""
    trimmed = tokens[trim:len(tokens) - trim]
    return sliding_window_view(trimmed, context, axis=0).swapaxes(1, 2)


def pca_histories(features, pca, trim):
    mean, sd, axes = pca
    return histories(((features - mean) / sd) @ axes, trim=trim)


def scored_histories(tokens, context):
    # Keep the paper's target indices; longer histories can read earlier EMG in this trial.
    start = SCORED.start - context + 1
    if start < 0:
        raise ValueError("Context exceeds the EMG available before the first scored target")
    return histories(tokens[start:-TRIM], trim=0, context=context)


def held_out_inputs(root, subjects, pca):
    trials = project(read_split(root, subjects), pca)
    return held_out_trials(trials, subjects, HISTORY)


def held_out_trials(trials, subjects, context, *, budgets=BUDGETS):
    inputs = {}
    for subject in subjects:
        tokens, raw = trials[subject, 1]
        calibration = histories(tokens, trim=0, context=context)
        prefix_targets = {s: calibration_target(raw, s, context) for s in budgets}
        scoring = {}
        for trial in range(2, 6):
            tokens, raw = trials[subject, trial]
            scoring[trial] = (scored_histories(tokens, context), windowed_force(raw)[SCORED], raw)
        inputs[subject] = (calibration, prefix_targets, scoring)
    return inputs


def base_error(inputs, predict):
    errors = [np.sqrt(np.mean((predict(x) - y)**2, axis=0))
              for _, _, trials in inputs.values() for x, y, _ in trials.values()]
    return float(np.mean(errors))


def held_out_predictions(inputs, predict):
    data = {}
    for subject, (calibration, targets, trials) in inputs.items():
        # Each prediction sees only its own complete history, including during calibration.
        base = predict(calibration)
        prefixes = {s: (base[:len(y)], y) for s, y in targets.items()}
        scored = {t: (predict(x), y, raw) for t, (x, y, raw) in trials.items()}
        data[subject] = (prefixes, scored)
    return data


def linear_prediction(weights, windows):
    return np.ascontiguousarray(windows.reshape(len(windows), -1)) @ weights


def fit_linear(names, train, validate):
    width = int(np.prod(train[0][0].shape[1:]))
    gram = np.zeros((width, width))
    cross = np.zeros((width, len(FINGERS)))
    for windows, target in train:
        design = np.ascontiguousarray(windows.reshape(len(windows), -1))
        gram += design.T @ design
        cross += design.T @ target
    if "fir" in names:
        weights, rank = truncated_fir(gram.copy(), cross)
        print(f"FIR retained {rank}/{width} directions.", flush=True)
        yield "fir", "", "", "", partial(linear_prediction, weights)
    if "ridge" in names:
        count = sum(len(y) for _, y in train)
        best_score = np.inf
        for alpha in RIDGE_ALPHAS:
            penalized = gram.copy()
            penalized.flat[::width + 1] += count * alpha
            weights = linalg.solve(penalized, cross, assume_a="pos", overwrite_a=True)
            predict = partial(linear_prediction, weights)
            score = validate(predict)
            print(f"Ridge alpha {alpha:g}, validation {score:.6f} V", flush=True)
            if score < best_score:
                best_score, best_alpha, best_predict = score, alpha, predict
        yield "ridge", "", "", best_alpha, best_predict


def benchmark_cpu(root, pca, windows, predictors):
    torch.set_num_threads(1)
    timings = {}
    path = root / "random_dataset" / "subject01_session1" / "random_preprocess_sample1"
    emg = read_volts(path, EMG_HZ, 256).reshape(-1, WINDOW, 256)
    mean, sd, axes = pca
    axes = np.ascontiguousarray(axes)

    def measure(name, operation):
        times = []
        for i in range(220):
            start = perf_counter_ns()
            operation(i)
            times.append((perf_counter_ns() - start) / 1e6)
        median, p95 = np.percentile(times[20:], [50, 95])
        timings[name] = dict(first_ms=times[0], median_ms=median, p95_ms=p95)
        print(f"{name} CPU ms: first {times[0]:.4f}, warm median {median:.4f}, p95 {p95:.4f}")

    measure("EMG features + PCA", lambda i: ((emg_features(emg[i]) - mean) / sd) @ axes)
    for name, predict in predictors.items():
        measure(name, lambda i: predict(windows[i:i + 1]))
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models", nargs="+", choices=("fir", "ridge", *SEQUENCE_MODELS), default=MODELS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="Neural initialization and shuffle seeds")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), help="Neural training and inference device")
    parser.add_argument("--cpu-latency", action="store_true", help="Time batch-one CPU inference after scoring")
    args = parser.parse_args()
    names = list(dict.fromkeys(args.models))
    seeds = list(dict.fromkeys(args.seeds))
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    run_name = "cross_user_models"
    if tuple(names) != MODELS or tuple(seeds) != SEEDS:
        run_name = "comparison_" + "_".join(names)
        if set(SEQUENCE_MODELS).intersection(names):
            run_name += "_" + "_".join(map(str, seeds))
    output = args.output or Path("results") / f"{run_name}.csv"
    print("Fitting PCA on subjects 01–14.", flush=True)
    training = read_split(args.data, TRAIN)
    pca = pca_from_training([emg for emg, _ in training.values()])
    training = project(training, pca)
    train = [(histories(tokens), windowed_force(raw)[SCORED]) for tokens, raw in training.values()]
    observed = np.concatenate([y for _, y in train])
    mean, sd = observed.mean(axis=0), observed.std(axis=0, ddof=1)
    validation = held_out_inputs(args.data, VALIDATION, pca)
    validate = partial(base_error, validation)

    fits = list(fit_linear(names, train, validate)) if {"fir", "ridge"}.intersection(names) else []
    cpu_predictors = {name: predict for name, _, _, _, predict in fits}
    for name in names:
        if name in SEQUENCE_MODELS:
            print(f"Training {name} on {device}.", flush=True)
            for seed in seeds:
                model, epoch = fit_sequence(name, train, validate, mean, sd, seed, device)
                fits.append((name, seed, epoch, "", partial(predict_volts, model, mean, sd)))
                if args.cpu_latency and seed == seeds[0]:
                    cpu_predictors[name] = partial(predict_volts, deepcopy(model).cpu(), mean, sd)

    rows = []
    selected = []
    for name, seed, epoch, alpha, predict in fits:
        data = held_out_predictions(validation, predict)
        penalty = min(PENALTIES, key=lambda p: validation_rmse(data, sd, p))
        metadata = dict(model=name, seed=seed, epoch=epoch, ridge_alpha=alpha)
        selected.append((metadata, predict, penalty))
        for subject, predictions in data.items():
            rows.extend(metadata | row for row in score_subject(args.data, "validation", subject, predictions, sd, penalty))

    test = held_out_inputs(args.data, TEST, pca)
    for metadata, predict, penalty in selected:
        for subject, predictions in held_out_predictions(test, predict).items():
            rows.extend(metadata | row for row in score_subject(args.data, "test", subject, predictions, sd, penalty))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        pending = Path(staging) / output.name
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(output)
    print(f"Saved {len(rows)} trial/finger scores to {output}.")
    for name in names:
        for seconds in (0, *BUDGETS):
            group = [r for r in rows if r["model"] == name and r["split"] == "test" and r["calibration_s"] == seconds]
            print(f"{name:11s} {seconds:2d} s: {np.mean([r['rmse_pct_mvc'] for r in group]):.4f} %MVC, "
                  f"{np.mean([r['rmse_v'] for r in group]):.5f} V")
    if args.cpu_latency:
        benchmark_cpu(args.data, pca, train[0][0], cpu_predictors)


if __name__ == "__main__":
    main()
