# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Reproduce Jiang et al., Table VII, from the HySER Random and MVC recordings."""

import argparse
import csv
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import linalg, signal
import wfdb


FINGERS = ("thumb", "index", "middle", "ring", "little")
EMG_HZ, FORCE_HZ = 2048, 100
WINDOW, HISTORY, TRIM = 40, 21, 100
THRESHOLD = 0.0004  # volts, for zero crossings and slope sign changes


def read_volts(path, hz, channels, *, names=None, stop=None):
    record = wfdb.read_record(path, layout="uniform", channel_names=names, stop=stop)
    values = record.signals.values
    if record.metadata.fs != hz or values.shape[1] != channels:
        raise ValueError(f"Unexpected sampling rate or channel count in {path}")
    signals = record.metadata.signals
    expected = names if names is not None else (FINGERS if channels == 5 else None)
    if expected is not None and tuple(s.name for s in signals) != tuple(expected):
        raise ValueError(f"Unexpected channel order in {path}")
    if any(s.units != "V" for s in signals):
        raise ValueError(f"Expected physical volts in {path}")
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite signal in {path}")
    return values


def emg_features(emg):
    blocks = emg.reshape(-1, WINDOW, emg.shape[1])
    step = np.diff(blocks, axis=1)
    large = np.abs(step) > THRESHOLD
    rms = np.sqrt(np.mean(blocks**2, axis=1))
    wl = np.sum(np.abs(step), axis=1) * (EMG_HZ / WINDOW)
    zc = ((blocks[:, 1:] * blocks[:, :-1] < 0) & large).sum(axis=1)
    ssc = ((step[:, 1:] * step[:, :-1] < 0) & (large[:, 1:] | large[:, :-1])).sum(axis=1)
    return np.concatenate((rms, wl, zc, ssc), axis=1)


def mvc_scales(directory):
    scales = np.empty((2, len(FINGERS)))
    for direction, name in enumerate(("flexion", "extension")):
        for finger in range(len(FINGERS)):
            record = directory / f"mvc_force_finger{finger + 1}_{name}"
            force = np.abs(read_volts(record, FORCE_HZ, 5)[:, finger])
            scales[direction, finger] = np.partition(force, -200)[-200:].mean()
    if np.any(scales <= 0):
        raise ValueError(f"Zero MVC reference in {directory}")
    return scales


def percent_mvc(force, scales):
    return 100 * force / np.where(force < 0, scales[0], scales[1])


def windowed_force(force):
    b, a = signal.butter(8, 10, fs=FORCE_HZ)
    smooth = signal.filtfilt(b, a, force, axis=0, padlen=3 * (len(b) - 1))
    aligned = signal.resample_poly(smooth, EMG_HZ, FORCE_HZ, axis=0)
    end = len(aligned) // WINDOW * WINDOW
    return aligned[:end].reshape(-1, WINDOW, len(FINGERS)).mean(axis=1)


def force_targets(force, scales):
    return windowed_force(percent_mvc(force, scales))


def pca_from_training(training):
    samples = np.concatenate(training)
    mean = samples.mean(axis=0)
    scale = samples.std(axis=0, ddof=1)
    scale[scale == 0] = 1
    samples -= mean
    samples /= scale
    covariance = samples.T @ samples / (len(samples) - 1)
    count = covariance.shape[0]
    _, axes = linalg.eigh(covariance, subset_by_index=(count - 200, count - 1))
    return mean, scale, axes[:, ::-1]


def design_matrix(features, mean, scale, axes, *, trim=TRIM):
    scores = ((features[trim:len(features) - trim] - mean) / scale) @ axes
    windows = sliding_window_view(scores, HISTORY, axis=0)
    # One row per prediction, with current-to-oldest samples for each component.
    return windows[:, :, ::-1].reshape(len(windows), -1)


def session_trials(root, subject, session):
    """Load each trial's full EMG feature sequence and its scored %MVC targets."""
    label = f"subject{subject:02d}_session{session}"
    trials = root / "random_dataset" / label
    scales = mvc_scales(root / "mvc_dataset" / label)
    features, targets = [], []
    for trial in range(1, 6):
        emg = read_volts(trials / f"random_preprocess_sample{trial}", EMG_HZ, 256)
        force = read_volts(trials / f"random_force_sample{trial}", FORCE_HZ, 5)
        features.append(emg_features(emg))
        target = force_targets(force, scales)
        if len(target) != len(features[-1]):
            raise ValueError(f"Force and EMG lengths differ in {label}, trial {trial}")
        targets.append(target[TRIM + HISTORY - 1:-TRIM])
    return features, targets


def trial_folds(features):
    """Fit scaling and PCA on the other four trials for each held-out trial."""
    for test in range(len(features)):
        train = [i for i in range(len(features)) if i != test]
        yield test, train, pca_from_training([features[i] for i in train])


def metrics(prediction, actual):
    error = prediction - actual
    rmse = np.sqrt(np.mean(error**2, axis=0))
    mae = np.mean(np.abs(error), axis=0)
    variance = np.sum((actual - actual.mean(axis=0))**2, axis=0)
    # R² is undefined for a finger with constant measured force, including a perfect prediction.
    ratio = np.full(variance.shape, np.nan)
    np.divide(np.sum(error**2, axis=0), variance, out=ratio,
              where=(variance > 0) & (np.ptp(actual, axis=0) > 0))
    return rmse, mae, 1 - ratio


def evaluate_session(root, subject, session):
    features, targets = session_trials(root, subject, session)
    for test, train, pca in trial_folds(features):
        design = np.concatenate([design_matrix(features[i], *pca) for i in train])
        observed = np.concatenate([targets[i] for i in train])
        weights, _, rank, _ = linalg.lstsq(design, observed, cond=0.05, lapack_driver="gelsd")
        prediction = design_matrix(features[test], *pca) @ weights
        actual = targets[test]
        rmse, mae, r2 = metrics(prediction, actual)
        for i, finger in enumerate(FINGERS):
            yield (subject, session, test + 1, finger, len(actual), rank, rmse[i], mae[i], r2[i])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--subjects", type=int, nargs="+", choices=range(1, 21), default=range(1, 21))
    parser.add_argument("--sessions", type=int, nargs="+", choices=(1, 2), default=(1, 2))
    parser.add_argument("--output", type=Path, required=True, help="CSV of held-out trial metrics")
    args = parser.parse_args()
    rows = []
    for subject in sorted(set(args.subjects)):
        for session in sorted(set(args.sessions)):
            scores = list(evaluate_session(args.data, subject, session))
            rows.extend(scores)
            print(f"Subject {subject:02d}, session {session}: {np.mean([r[6] for r in scores]):.4f} %MVC", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("subject", "session", "test_trial", "finger", "n_windows", "svd_rank",
                         "rmse_pct_mvc", "mae_pct_mvc", "r2"))
        writer.writerows(rows)
    print(f"Mean RMSE over {len(rows) // 5} held-out trials: {np.mean([r[6] for r in rows]):.4f} %MVC")


if __name__ == "__main__":
    main()
