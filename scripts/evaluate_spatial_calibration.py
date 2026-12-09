# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Calibrate a frozen Mamba by combining predictions from shifted electrode maps."""

import argparse
from functools import partial
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from compare_models import histories
from cross_user_fir import PENALTIES, SCORED, TEST, VALIDATION, calibration_target, read_trial, trial_metrics
from evaluate_context_models import save_csv
from reproduce_random import EMG_HZ, FINGERS, HISTORY, TRIM, WINDOW, force_targets, mvc_scales, windowed_force
from sequence_models import predict_volts
from train_context_models import MODEL_DIR, load_model


SECONDS, SEED = 5, 17
RADII = (1, 2)


class Setting(NamedTuple):
    method: str
    radius: int
    penalty: float | None = None
    gain: float = 1.0


def offsets(radius):
    return tuple(product(range(-radius, radius + 1), repeat=2))


def shift_features(features, dr, dc):
    # The four feature blocks each contain ED, EP, FD and FP in 8-by-8 header order.
    grid = np.arange(4 * 256).reshape(4, 4, 8, 8)
    rows = (np.arange(8) + dr).clip(0, 7)
    cols = (np.arange(8) + dc).clip(0, 7)
    indices = grid.take(rows, axis=2).take(cols, axis=3)
    return features[:, indices.ravel()]


def view_predictions(features, shifts, pca, predict, *, prefix):
    if prefix:
        features = features[:SECONDS * EMG_HZ // WINDOW]
    mean, sd, axes = pca
    views = []
    for dr, dc in shifts:
        tokens = ((shift_features(features, dr, dc) - mean) / sd) @ axes
        views.append(predict(histories(tokens, trim=0 if prefix else TRIM)))
    return np.stack(views)


def fit_weights(views, labels, target_sd, penalty):
    """Fit one coefficient per shift, shared across all five fingers and timestamps."""
    count = len(views)
    design = (views / target_sd).reshape(count, -1)
    prior = np.full(count, 1 / count)
    residual = (labels / target_sd).ravel() - prior @ design
    gram = design @ design.T + count * penalty * np.eye(count)
    return prior + np.linalg.solve(gram, design @ residual)


def read_subject(root, subject, shifts, pca, predict):
    emg, raw = read_trial(root, subject, 1)
    prefix = view_predictions(emg, shifts, pca, predict, prefix=True)
    labels = calibration_target(raw, SECONDS)
    scales = mvc_scales(root / "mvc_dataset" / f"subject{subject:02d}_session1")
    trials = {}
    for t in range(2, 6):
        emg, raw = read_trial(root, subject, t)
        views = view_predictions(emg, shifts, pca, predict, prefix=False)
        trials[t] = views, windowed_force(raw)[SCORED], force_targets(raw, scales)[SCORED]
    return prefix, labels, scales, trials


def score(data, shifts, setting, target_sd):
    indices = [i for i, (dr, dc) in enumerate(shifts) if max(abs(dr), abs(dc)) <= setting.radius]
    for subject, (prefix, labels, scales, trials) in data.items():
        if setting.penalty is None:
            weights = np.full(len(indices), setting.gain / len(indices))
            seconds, count = 0, 0
        else:
            weights = fit_weights(prefix[indices], labels, target_sd, setting.penalty)
            seconds, count = SECONDS, len(labels)
        for t, (views, actual_v, actual_pct) in trials.items():
            prediction = np.einsum("s,stf->tf", weights, views[indices])
            values = trial_metrics(prediction, actual_v, actual_pct, scales)
            for i, finger in enumerate(FINGERS):
                yield dict(subject=subject, session=1, test_trial=t, finger=finger, method=setting.method,
                           seed=SEED, context=HISTORY, radius=setting.radius, n_views=len(indices),
                           penalty=setting.penalty, prior_gain=setting.gain,
                           calibration_s=seconds, calibration_windows=count, test_windows=len(prediction),
                           **{key: vector[i] for key, vector in values.items()})


def select_settings(validation, shifts, sd):
    settings = [Setting("fixed_gain", 0, gain=g) for g in (0.25, 0.5, 0.75, 1.0)]
    settings += [Setting("single_gain" if radius == 0 else "spatial_ridge", radius, penalty)
                 for radius in (0, *RADII) for penalty in PENALTIES]
    scores = {}
    for setting in settings:
        rows = list(score(validation, shifts, setting, sd))
        scores[setting] = {f"validation_{key}": np.mean([r[key] for r in rows])
                           for key in ("rmse_pct_mvc", "rmse_v")}
    winners = {}
    for method in ("fixed_gain", "single_gain", "spatial_ridge"):
        candidates = (s for s in settings if s.method == method)
        winners[method] = min(candidates, key=lambda s: scores[s]["validation_rmse_pct_mvc"])
    selection = [dict(**s._asdict(), **scores[s], selected=s == winners[s.method]) for s in settings]
    spatial = winners["spatial_ridge"]
    return [Setting("original", 0), winners["fixed_gain"], winners["single_gain"],
            Setting("uniform_shifts", spatial.radius), spatial], selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--output", type=Path, default=Path("results"), help="Directory for the two score CSVs")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    model, _, _ = load_model(MODEL_DIR, "mamba", HISTORY, SEED, device)
    with np.load(MODEL_DIR / "preprocessing.npz") as saved:
        pca = (saved["feature_mean"], saved["feature_sd"], np.ascontiguousarray(saved["axes"]))
        sd = saved["target_sd"]
        predict = partial(predict_volts, model, saved["target_mean"], sd)

    args.output.mkdir(parents=True, exist_ok=True)
    shifts = offsets(max(RADII))
    print(f"Computing validation predictions on {device}.", flush=True)
    validation = {s: read_subject(args.data, s, shifts, pca, predict) for s in VALIDATION}
    settings, selection = select_settings(validation, shifts, sd)
    save_csv(args.output / "spatial_calibration_selection.csv", selection)
    selected = settings[-1]
    print(f"Selected radius {selected.radius}, penalty {selected.penalty} before test.", flush=True)
    rows = [dict(split="validation", **r) for setting in settings for r in score(validation, shifts, setting, sd)]

    shifts = offsets(selected.radius)
    test = {s: read_subject(args.data, s, shifts, pca, predict) for s in TEST}
    for setting in settings:
        group = list(score(test, shifts, setting, sd))
        rows.extend(dict(split="test", **r) for r in group)
        print(f"{setting.method}: test RMSE {np.mean([r['rmse_pct_mvc'] for r in group]):.4f} %MVC")
    save_csv(args.output / "spatial_calibration.csv", rows)


if __name__ == "__main__":
    main()
