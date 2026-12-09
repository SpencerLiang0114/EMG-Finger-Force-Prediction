# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Fit a sparse raw-EMG decoder and measure new-person and next-day calibration."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns
from typing import NamedTuple

import numpy as np
from scipy import linalg

from cross_user_fir import PENALTIES, SCORED, TEST, TRAIN, VALIDATION, trial_metrics
from reproduce_random import (EMG_HZ, FINGERS, FORCE_HZ, TRIM, WINDOW, force_targets, mvc_scales,
                              read_volts, windowed_force)
from result_io import save_csv
from wearable_decoder import DENSE_ELECTRODES, ELECTRODES, EMGStream, ForceDecoder, prefix_pairs, read_emg


BUDGETS = (5, 25)
ALPHAS = (0.01, 0.1, 1.0, 10.0)
DATA = Path("data/hyser/2.0.0")
OUTPUT = Path("results/wearable")


class Trial(NamedTuple):
    features: np.ndarray
    force: np.ndarray
    scored_v: np.ndarray

    @property
    def scored_x(self):
        # Features begin at window 20. Drop 100 from both ends to score windows 120–1179.
        return self.features[TRIM:-TRIM]


def load_session(root, subject, session, electrodes, *, ordered=False):
    directory = root / "random_dataset" / f"subject{subject:02d}_session{session}"
    trials = []
    for t in range(1, 6):
        raw = read_emg(directory, t, electrodes)
        force = read_volts(directory / f"random_force_sample{t}", FORCE_HZ, len(FINGERS))
        if len(raw) * FORCE_HZ != len(force) * EMG_HZ:
            raise ValueError(f"EMG and force duration differ in {directory}, trial {t}")
        stream = EMGStream(len(electrodes))
        _, features = stream.push_histories(raw, 0) if ordered else stream.push(raw, 0)
        trials.append(Trial(features, force, windowed_force(force)[SCORED]))
    return trials


def grouped_folds():
    groups = [tuple(range(start, start + 4)) for start in range(1, 21, 4)]
    for i, test in enumerate(groups):
        validation = groups[(i + 1) % len(groups)]
        train = tuple(s for group in groups if group not in (test, validation) for s in group)
        yield train, validation, test


def validation_rmse(model, sessions, budgets):
    errors = []
    for trials in sessions:
        for seconds in budgets:
            fitted = model
            if seconds:
                fitted = model.calibrated(*prefix_pairs(trials[0].features, trials[0].force, seconds))
            for trial in trials[1:]:
                error = fitted.predict(trial.scored_x) - trial.scored_v
                errors.append(np.sqrt(np.mean(error**2, axis=0)))
    return float(np.mean(errors))


def select_decoder(training, validation, electrodes):
    x = np.concatenate([t.scored_x for trials in training for t in trials])
    y = np.concatenate([t.scored_v for trials in training for t in trials])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    x -= mean
    x /= scale
    bias = y.mean(axis=0)
    gram = x.T @ x / len(x)
    cross = x.T @ (y - bias) / len(x)
    candidates = []
    for alpha in ALPHAS:
        regularized = gram.copy()
        regularized.flat[::len(gram) + 1] += alpha
        weights = linalg.solve(regularized, cross, assume_a="pos")
        model = ForceDecoder(electrodes, mean, scale, weights, bias, PENALTIES[0])
        candidates.append((validation_rmse(model, validation, (0,)), alpha, model))
    _, best_alpha, base = min(candidates, key=lambda item: item[0])
    choices = [dict(stage="population", candidate=a, validation_rmse_v=e, selected=a == best_alpha)
               for e, a, _ in candidates]
    penalties = [(validation_rmse(replace(base, penalty=p), validation, BUDGETS), p) for p in PENALTIES]
    _, penalty = min(penalties)
    choices.extend(dict(stage="calibration", candidate=p, validation_rmse_v=e, selected=p == penalty)
                   for e, p in penalties)
    return replace(base, penalty=penalty), choices


def score_person(root, subject, sessions, base):
    carried = None
    for day, trials in enumerate(sessions, 1):
        support = trials[0]
        profiles = {}
        for seconds in BUDGETS:
            x, y = prefix_pairs(support.features, support.force, seconds)
            profiles[seconds] = base.calibrated(x, y), y.mean(axis=0)
        scales = mvc_scales(root / "mvc_dataset" / f"subject{subject:02d}_session{day}")
        for t, trial in enumerate(trials[1:], 2):
            x, actual = trial.scored_x, trial.scored_v
            target_pct = force_targets(trial.force, scales)[SCORED]
            predictions = [("zero_force", 0, 0, np.zeros_like(actual)),
                           ("population", 0, 0, base.predict(x))]
            for seconds, (profile, mean_force) in profiles.items():
                fresh = profile.predict(x)
                predictions.extend([("prefix_mean", seconds, day, np.broadcast_to(mean_force, actual.shape)),
                                    ("fresh", seconds, day, fresh)])
                if seconds == 25:
                    # Keep each predicted value, but break its alignment with the measured contraction.
                    predictions.append(("time_shift", seconds, day, np.roll(fresh, len(fresh) // 2, axis=0)))
            if carried is not None:
                predictions.append(("carry", 25, 1, carried.predict(x)))
            for method, seconds, profile_day, predicted in predictions:
                values = trial_metrics(predicted, actual, target_pct, scales)
                for f, finger in enumerate(FINGERS):
                    yield dict(subject=subject, session=day, test_trial=t, finger=finger,
                               method=method, calibration_s=seconds, profile_session=profile_day,
                               test_windows=len(x), **{k: v[f] for k, v in values.items()})
        carried = profiles[25][0]


def time_updates(root, model, *, transform=None):
    directory = root / "random_dataset" / "subject18_session1"
    raw = read_emg(directory, 2, model.electrodes)
    stream = EMGStream(len(model.electrodes))
    times = []
    for start in range(0, len(raw), WINDOW):
        packet = raw[start:start + WINDOW]
        begin = perf_counter_ns()
        _, x = stream.push(packet, start) if transform is None else stream.push_histories(packet, start)
        if len(x):
            model.predict(x if transform is None else transform(x))
            times.append((perf_counter_ns() - begin) / 1e6)
    warmup = 20
    steady = np.array(times[warmup:])
    return dict(channels=len(model.electrodes), warmup_predictions=warmup, timed_predictions=len(steady),
                first_prediction_ms=times[0], median_ms=np.median(steady), p95_ms=np.percentile(steady, 95),
                p99_ms=np.percentile(steady, 99), deadline_ms=1e3 * WINDOW / EMG_HZ,
                missed_deadlines=int((steady > 1e3 * WINDOW / EMG_HZ).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, selections, timings = [], [], []
    folds = [("reference", 0, tuple(TRAIN), tuple(VALIDATION), tuple(TEST))]
    folds.extend(("grouped", i, *fold) for i, fold in enumerate(grouped_folds(), 1))
    for electrodes in (ELECTRODES, DENSE_ELECTRODES):
        sessions = {}

        def recordings(s, day):
            if (s, day) not in sessions:
                sessions[s, day] = load_session(args.data, s, day, electrodes)
            return sessions[s, day]

        for protocol, fold_id, train, valid, test in folds:
            tag = dict(protocol=protocol, fold=fold_id, channels=len(electrodes))
            print(f"{protocol} {fold_id}, {len(electrodes)} channels: fitting on {train}", flush=True)
            model, choices = select_decoder([recordings(s, 1) for s in train],
                                            [recordings(s, 1) for s in valid], electrodes)
            for choice in choices:
                selections.append(dict(**tag, train=" ".join(map(str, train)), validation=" ".join(map(str, valid)),
                                       test=" ".join(map(str, test)), **choice))
            print(f"Selected calibration penalty {model.penalty:g}. Scoring {test}.", flush=True)
            if protocol == "reference":
                filename = "decoder.npz" if electrodes == ELECTRODES else "decoder_256.npz"
                model.save(args.output / filename)
                timings.append(time_updates(args.data, model))
            for s in test:
                days = (recordings(s, 1), recordings(s, 2))
                rows.extend(dict(**tag, **row) for row in score_person(args.data, s, days, model))
    save_csv(args.output / "selections.csv", selections)
    save_csv(args.output / "scores.csv", rows)
    save_csv(args.output / "latency.csv", timings)
    print(f"Saved {len(rows):,} trial/finger scores to {args.output}.", flush=True)


if __name__ == "__main__":
    main()
