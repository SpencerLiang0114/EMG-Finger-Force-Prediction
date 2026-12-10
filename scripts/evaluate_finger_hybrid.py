# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Evaluate per-finger FIR and Transformer mixtures on the within-person HySER folds."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from finger_hybrid import FIRTransformer, KNOTS, fit_gate, fit_tables, predict_hybrid, trial_moments
from reproduce_random import FINGERS, TRIM, metrics, session_trials
from result_io import save_csv, save_npz


DATA = Path("data/hyser/2.0.0")
OUTPUT = Path("results/within_subject_hybrid")
SEED = 17
MODELS = ("fir", "transformer", "equal_blend", "shared_blend", "finger_blend", "adaptive_hybrid")


def session_predictions(root, subject, session, device):
    features, targets = session_trials(root, subject, session)
    trials = list(zip(features, targets, strict=True))
    for test, (x, y) in enumerate(trials):
        experts = FIRTransformer.fit(trials[:test] + trials[test + 1:], device=device, seed=SEED)
        yield test + 1, y, *experts.predict_experts(x[TRIM:-TRIM])


def collect_predictions(root, device):
    keys, measured, linear, neural = [], [], [], []
    for subject in range(1, 21):
        for session in (1, 2):
            for trial, y, fir, transformer in session_predictions(root, subject, session, device):
                keys.append((subject, session, trial))
                measured.append(y.astype(np.float32))
                linear.append(fir.astype(np.float32))
                neural.append(transformer.astype(np.float32))
            print(f"Predicted subject {subject:02d}, session {session}.", flush=True)
    return dict(keys=np.array(keys), measured=np.stack(measured), fir=np.stack(linear),
                transformer=np.stack(neural), fingers=np.array(FINGERS), seed=SEED, device=device)


def held_out_tables(subjects, constant, adaptive):
    for subject in np.unique(subjects):
        test = subjects == subject
        yield subject, test, fit_tables(constant[~test], adaptive[~test])


def paired_results(protocol, subjects, errors):
    people = np.unique(subjects)
    draws = np.random.default_rng(SEED).integers(len(people), size=(20000, len(people)))
    summaries = {name: np.column_stack((values, values.mean(axis=1), values.max(axis=1)))
                 for name, values in errors.items()}
    labels = (*FINGERS, "all", "worst_per_trial")
    for reference in (name for name in MODELS[:-1] if name in errors):
        for finger, before, after in zip(labels, summaries[reference].T, summaries["adaptive_hybrid"].T, strict=True):
            delta = after - before
            by_person = np.array([delta[subjects == p].mean() for p in people])
            low, high = np.percentile(by_person[draws].mean(axis=1), [2.5, 97.5])
            yield dict(protocol=protocol, reference=reference, finger=finger, reference_rmse=before.mean(),
                       hybrid_rmse=after.mean(), delta_points=by_person.mean(), ci95_low=low,
                       ci95_high=high, participants_improved=int((by_person < 0).sum()),
                       participants=len(people), trials_improved=int((delta < 0).sum()), trials=len(delta))


def force_band_results(subject, measured, predictions):
    magnitude = np.abs(measured)
    for low, high in zip(KNOTS, (*KNOTS[1:], np.inf), strict=True):
        included = (magnitude >= low) & (magnitude < high)
        count = included.sum(axis=(0, 1))
        rmse = {}
        for name in ("fir", "transformer", "adaptive_hybrid"):
            squared = np.where(included, (predictions[name] - measured)**2, 0.).sum(axis=(0, 1))
            rmse[name] = np.sqrt(squared / np.maximum(count, 1))
        for f, finger in enumerate(FINGERS):
            if count[f]:
                yield dict(subject=subject, finger=finger, lower_pct_mvc=low, upper_pct_mvc=high,
                           n_windows=count[f], **{name: values[f] for name, values in rmse.items()})


def evaluate(archive, output):
    keys = archive["keys"]
    expected = {(s, d, t) for s in range(1, 21) for d in (1, 2) for t in range(1, 6)}
    if (len(keys) != len(expected) or set(map(tuple, keys)) != expected or
            tuple(archive["fingers"]) != FINGERS or int(archive["seed"]) != SEED):
        raise ValueError("Expected the 200 seed-17 within-person trial predictions in benchmark finger order")
    measured, fir, transformer = (np.asarray(archive[k], dtype=np.float64) for k in ("measured", "fir", "transformer"))
    if measured.shape != (len(keys), 1060, len(FINGERS)):
        raise ValueError("Expected the benchmark's 1,060 scored timestamps and five force targets per trial")
    constant = trial_moments(measured, fir, transformer, adaptive=False)
    adaptive = trial_moments(measured, fir, transformer, adaptive=True)
    subjects = keys[:, 0]
    rows, bands, shared_weights, finger_weights, tables = [], [], [], [], []
    errors = {name: np.empty((len(keys), len(FINGERS))) for name in MODELS}
    for subject, test, (shared, finger, table) in held_out_tables(subjects, constant, adaptive):
        shared_weights.append(shared)
        finger_weights.append(finger)
        tables.append(table)
        linear, neural = fir[test], transformer[test]
        predictions = {"fir": linear, "transformer": neural}
        for name, weight in (("equal_blend", 0.5), ("shared_blend", shared), ("finger_blend", finger)):
            predictions[name] = weight * linear + (1 - weight) * neural
        predictions["adaptive_hybrid"] = predict_hybrid(linear, neural, table)
        bands.extend(force_band_results(subject, measured[test], predictions))
        for name, predicted in predictions.items():
            for i, values in zip(np.flatnonzero(test), predicted, strict=True):
                rmse, mae, r2 = metrics(values, measured[i])
                errors[name][i] = rmse
                _, session, trial = keys[i]
                for f, label in enumerate(FINGERS):
                    rows.append(dict(model=name, subject=subject, session=session, test_trial=trial,
                                     finger=label, n_windows=len(values), rmse_pct_mvc=rmse[f],
                                     mae_pct_mvc=mae[f], r2=r2[f]))
    paired = list(paired_results("leave_one_wearer_out", subjects, errors))
    # A single frozen gate is tested on all six remaining people together.
    train = subjects <= 14
    fixed_table = fit_gate(adaptive[train])
    fixed_prediction = predict_hybrid(fir[~train], transformer[~train], fixed_table)
    fixed_errors = {name: errors[name][~train] for name in ("fir", "transformer")}
    fixed_errors["adaptive_hybrid"] = np.sqrt(((fixed_prediction - measured[~train])**2).mean(axis=1))
    paired.extend(paired_results("train_01_14_test_15_20", subjects[~train], fixed_errors))
    # The all-participant gate is for subsequent inference. All scores above used an excluded-wearer gate.
    deployment_table = fit_gate(adaptive)
    save_csv(output / "scores.csv", rows)
    save_csv(output / "paired.csv", paired)
    save_csv(output / "force_bands.csv", bands)
    save_npz(output / "gates.npz", fingers=FINGERS, knots=KNOTS, held_out_subjects=np.unique(subjects),
             held_out_shared=shared_weights, held_out_finger=finger_weights, held_out_tables=tables,
             fixed_train_subjects=np.unique(subjects[train]), fixed_table=fixed_table, deployment_table=deployment_table)
    for name in MODELS:
        print(f"{name:16} {errors[name].mean():.4f} %MVC")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--score-only", action="store_true", help="Refit and score the gates from saved expert predictions")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "expert_predictions.npz"
    if not args.score_only:
        device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        arrays = collect_predictions(args.data, device)
        with TemporaryDirectory(dir=args.output) as directory:
            pending = Path(directory) / path.name
            np.savez_compressed(pending, **arrays)
            pending.replace(path)
    with np.load(path) as archive:
        evaluate(archive, args.output)


if __name__ == "__main__":
    main()
