# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Compare local EMG residual calibration with fixed-gain Mamba and the five-second FIR."""

import argparse
from functools import partial
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import linalg
from scipy.spatial.distance import cdist
import torch

from compare_models import histories
from cross_user_fir import SCORED, TEST, VALIDATION, calibration_target, fit_affine, read_trial, train_base, trial_metrics
from evaluate_context_models import save_csv
from evaluate_spatial_calibration import SECONDS, SEED
from reproduce_random import EMG_HZ, FINGERS, HISTORY, TRIM, WINDOW, design_matrix, force_targets, mvc_scales, windowed_force
from sequence_models import predict_volts
from train_context_models import MODEL_DIR, load_model


class Inputs(NamedTuple):
    emg: np.ndarray  # Mean PCA token over the same 21 windows seen by Mamba.
    mamba: np.ndarray
    fir: np.ndarray


class LocalSetting(NamedTuple):
    gain: float
    width: float
    penalty: float


def local_predictor(support, labels, setting):
    distances = cdist(support.emg, support.emg, "sqeuclidean")
    bandwidth_sq = setting.width**2 * max(np.median(distances), np.finfo(float).eps)
    kernel = np.exp(-0.5 * distances / bandwidth_sq)
    kernel.flat[::len(kernel) + 1] += setting.penalty
    coefficients = linalg.solve(kernel, labels - setting.gain * support.mamba, assume_a="pos")

    def predict(inputs):
        distances = cdist(inputs.emg, support.emg, "sqeuclidean")
        return setting.gain * inputs.mamba + np.exp(-0.5 * distances / bandwidth_sq) @ coefficients

    return predict


def read_subject(root, subject, session, pca, predict, fir_pca, fir_weights):
    def read(t):
        features, raw = read_trial(root, subject, t, session=session)
        if t == 1:
            features = features[:SECONDS * EMG_HZ // WINDOW]
        trim = 0 if t == 1 else TRIM
        tokens = ((features - pca[0]) / pca[1]) @ pca[2]
        windows = histories(tokens, trim=trim)
        fir = design_matrix(features, *fir_pca, trim=trim) @ fir_weights
        return Inputs(windows.mean(axis=1), predict(windows), fir), raw

    support, raw = read(1)
    labels = calibration_target(raw, SECONDS)
    scales = mvc_scales(root / "mvc_dataset" / f"subject{subject:02d}_session{session}")
    trials = {}
    for t in range(2, 6):
        inputs, raw = read(t)
        trials[t] = inputs, windowed_force(raw)[SCORED], force_targets(raw, scales)[SCORED]
    return support, labels, scales, trials


def score(data, method, setting, fir_sd):
    for subject, (support, labels, scales, trials) in data.items():
        if method == "local_residual":
            predict = local_predictor(support, labels, setting)
        elif method == "fir":
            slope, offset = fit_affine(support.fir, labels, fir_sd, penalty=10)
        elif method != "fixed_gain":
            raise ValueError(f"Unknown method {method}")
        for t, (inputs, actual_v, actual_pct) in trials.items():
            if method == "local_residual":
                prediction = predict(inputs)
            elif method == "fir":
                prediction = inputs.fir * slope + offset
            else:
                prediction = setting.gain * inputs.mamba
            values = trial_metrics(prediction, actual_v, actual_pct, scales)
            for i, finger in enumerate(FINGERS):
                yield dict(subject=subject, test_trial=t, finger=finger, method=method,
                           seed=SEED if method != "fir" else None, context=HISTORY,
                           gain=setting.gain if method != "fir" else None,
                           width=setting.width if method == "local_residual" else None,
                           penalty={"local_residual": setting.penalty, "fir": 10, "fixed_gain": None}[method],
                           calibration_s=0 if method == "fixed_gain" else SECONDS,
                           calibration_windows=0 if method == "fixed_gain" else len(labels),
                           test_windows=len(prediction), **{k: v[i] for k, v in values.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    model, _, _ = load_model(MODEL_DIR, "mamba", HISTORY, SEED, device)
    with np.load(MODEL_DIR / "preprocessing.npz") as saved:
        pca = saved["feature_mean"], saved["feature_sd"], np.ascontiguousarray(saved["axes"])
        predict = partial(predict_volts, model, saved["target_mean"], saved["target_sd"])
    fir_pca, fir_weights, fir_sd = train_base(args.data)

    def load(subjects, session):
        return {s: read_subject(args.data, s, session, pca, predict, fir_pca, fir_weights) for s in subjects}

    validation = load(VALIDATION, 1)
    selection = []
    for values in product((0.0, 0.5, 1.0), (0.33, 1.0, 3.0), (0.01, 1.0, 10.0)):
        setting = LocalSetting(*values)
        group = list(score(validation, "local_residual", setting, fir_sd))
        selection.append(dict(**setting._asdict(), validation_rmse_pct_mvc=np.mean([r["rmse_pct_mvc"] for r in group]),
                              validation_rmse_v=np.mean([r["rmse_v"] for r in group])))
    best = min(selection, key=lambda r: r["validation_rmse_pct_mvc"])
    chosen = LocalSetting(*(best[k] for k in LocalSetting._fields))
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / "local_calibration_selection.csv", [dict(r, selected=r is best) for r in selection])
    print(f"Selected {chosen} on session-1 validation before loading test recordings.", flush=True)

    rows = []
    for split, session in (("validation", 1), ("test", 1), ("replication", 2)):
        data = validation if split == "validation" else load(TEST, session)
        for method in ("fir", "fixed_gain", "local_residual"):
            group = list(score(data, method, chosen, fir_sd))
            rows.extend(dict(split=split, session=session, **r) for r in group)
            print(f"{split} session {session}, {method}: {np.mean([r['rmse_pct_mvc'] for r in group]):.4f} %MVC",
                  flush=True)
    save_csv(args.output / "local_calibration.csv", rows)


if __name__ == "__main__":
    main()
