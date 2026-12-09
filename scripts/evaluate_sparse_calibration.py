# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Compare sparse fingertip measurements with the original continuous calibration on identical trials."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import linalg

from cross_user_fir import SCORED, TEST, TRAIN, VALIDATION, trial_metrics
from evaluate_wearable import BUDGETS, DATA, grouped_folds, load_session, select_decoder
from force_signal import EMG_HZ, FINGERS, FORCE_HZ, HISTORY, WINDOW
from recording_io import write_measurements
from reproduce_random import force_targets, mvc_scales
from result_io import save_csv
from sparse_calibration import CalibrationModel, match_windows
from wearable_decoder import ELECTRODES, prefix_pairs


RATES = (1, 5, 20)
PRIMARY_SECONDS, PRIMARY_HZ = 25, 5
STRENGTHS = (0.001, 0.01, 0.1, 1.0)
MARGIN = 0.5  # Maximum prespecified increase in mean RMSE, in percentage points of MVC.
OUTPUT = Path("results/sparse_calibration")


def scheduled_measurements(force, seconds, hz):
    if len(force) < seconds * FORCE_HZ:
        raise ValueError("Incomplete force recording")
    indices = np.arange(0, seconds * FORCE_HZ, FORCE_HZ // hz)
    # Read only the scheduled raw force vectors. Filtering the dense labels would leak omitted measurements.
    return indices * EMG_HZ // FORCE_HZ, force[indices]


def sparse_pairs(trial, seconds, hz):
    if len(trial.features) < seconds * EMG_HZ // WINDOW - HISTORY + 1:
        raise ValueError("Incomplete EMG recording")
    return pair_measurements(trial, *scheduled_measurements(trial.force, seconds, hz))


def pair_measurements(trial, at, volts):
    ends = (np.arange(len(trial.features)) + HISTORY) * WINDOW
    return match_windows(ends, trial.features, at, volts)


def compressed_measurements(force):
    """Same 125 readings and same three warm-up readings as 25 s at 5 Hz, all inside five seconds."""
    early = [0, 20, 40]
    usable = np.rint(np.linspace(60, 5 * FORCE_HZ - 1, 122)).astype(int)
    indices = np.r_[early, usable]
    return indices * EMG_HZ // FORCE_HZ, force[indices]


def wearer_precision(base, training):
    """Estimate finger-specific coefficient covariance across day-one training participants."""
    heads = []
    for trials in training:
        x = np.concatenate([t.scored_x for t in trials])
        y = np.concatenate([t.scored_v for t in trials])
        fit = replace(base, penalty=0.01 * len(x)).calibrated(x, y)
        heads.append(np.vstack((fit.weights, fit.bias)))
    centered = np.stack(heads) - np.mean(heads, axis=0)
    eye = np.eye(len(base.mean) + 1)
    precisions = []
    for finger in range(len(FINGERS)):
        changes = centered[:, :, finger]
        cov = changes.T @ changes
        variance = np.trace(cov) / len(eye)
        # Shrink toward the identity because each fold has fewer wearers than coefficients.
        regularized = 0.75 * cov / variance + 0.25 * eye if variance > 0 else eye
        precisions.append(linalg.solve(regularized, eye, assume_a="pos"))
    return np.stack(precisions)


def fit_pairs(model, pairs):
    session = model.start()
    session.add_pairs(*pairs)
    return session.fit()


def select_priors(base, training, validation):
    identity = np.repeat(np.eye(len(base.mean) + 1)[None, :, :], len(FINGERS), axis=0)
    priors = {"isotropic": identity, "wearer": wearer_precision(base, training)}
    supports = [sparse_pairs(trials[0], PRIMARY_SECONDS, PRIMARY_HZ) for trials in validation]
    best, choices = {}, []
    for name, precision in priors.items():
        errors = []
        for strength in STRENGTHS:
            model = CalibrationModel(base, precision, strength)
            trial_errors = []
            for pairs, trials in zip(supports, validation, strict=True):
                fitted = fit_pairs(model, pairs)
                for trial in trials[1:]:
                    error = fitted.predict(trial.scored_x) - trial.scored_v
                    trial_errors.append(np.sqrt(np.mean(error**2, axis=0)))
            error = float(np.mean(trial_errors))
            errors.append((error, strength, model))
            choices.append(dict(prior=name, strength=strength, validation_rmse_v=error))
        best[name] = min(errors, key=lambda item: item[0])
    winner = min(best, key=lambda name: best[name][0])
    for row in choices:
        row["best_for_prior"] = row["strength"] == best[row["prior"]][1]
        row["selected"] = row["best_for_prior"] and row["prior"] == winner
    return {name: entry[2] for name, entry in best.items()}, winner, choices


def score_session(trials, scales, models, winner):
    base = models[winner].base
    support = trials[0]
    profiles = [("population", 0, 0, 0, 0, False, base)]
    for seconds in BUDGETS:
        x, y = prefix_pairs(support.features, support.force, seconds)
        profiles.append(("dense", seconds, FORCE_HZ, seconds * FORCE_HZ, len(y), False, base.calibrated(x, y)))
        for hz in RATES:
            pairs = sparse_pairs(support, seconds, hz)
            for name, model in models.items():
                profiles.append((name, seconds, hz, seconds * hz, len(pairs[1]), name == winner, fit_pairs(model, pairs)))
    at, y = compressed_measurements(support.force)
    pairs = pair_measurements(support, at, y)
    profiles.append((winner, 5, None, len(at), len(pairs[1]), True, fit_pairs(models[winner], pairs)))
    for trial_id, trial in enumerate(trials[1:], 2):
        actual_pct = force_targets(trial.force, scales)[SCORED]
        for method, seconds, hz, count, used, selected, profile in profiles:
            predicted = profile.predict(trial.scored_x)
            values = trial_metrics(predicted, trial.scored_v, actual_pct, scales)
            for f, finger in enumerate(FINGERS):
                yield dict(test_trial=trial_id, finger=finger, method=method, calibration_s=seconds,
                           force_hz=hz, force_readings=count, fitted_pairs=used, selected=selected,
                           schedule="compressed" if hz is None else "regular", test_windows=len(predicted),
                           **{k: v[f] for k, v in values.items()})


def paired_comparison(reference, candidate, draws):
    keys = [(s, t, f) for s in range(1, 21) for t in range(2, 6) for f in FINGERS]
    if set(reference) != set(keys) or set(candidate) != set(keys):
        raise ValueError("Incomplete paired participant/trial/finger comparison")
    before, after = [np.array([group[k] for k in keys]).reshape(20, -1).mean(axis=1)
                     for group in (reference, candidate)]
    delta = after - before
    lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
    return dict(participants=len(delta), improved=int((delta < 0).sum()),
                reference_rmse_pct_mvc=before.mean(), candidate_rmse_pct_mvc=after.mean(),
                delta_points=delta.mean(), ci95_low=lo, ci95_high=hi)


def paired_summaries(rows):
    cells = defaultdict(dict)
    for r in rows:
        if r["protocol"] == "grouped" and (r["method"] == "dense" or r["selected"]):
            group = r["session"], r["calibration_s"], r["force_hz"]
            key = r["subject"], r["test_trial"], r["finger"]
            if key in cells[group]:
                raise ValueError(f"Duplicate test cell {key} in {group}")
            cells[group][key] = r["rmse_pct_mvc"]
    draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
    rates, schedules = [], []
    for day in (1, 2):
        for seconds in BUDGETS:
            for hz in RATES:
                effect = paired_comparison(cells[day, seconds, FORCE_HZ], cells[day, seconds, hz], draws)
                rates.append(dict(session=day, calibration_s=seconds, force_hz=hz, force_readings=seconds * hz,
                                  fewer_readings=FORCE_HZ // hz, **effect, margin_points=MARGIN,
                                  upper_ci_within_margin=effect["ci95_high"] <= MARGIN))
        effect = paired_comparison(cells[day, 5, None], cells[day, PRIMARY_SECONDS, PRIMARY_HZ], draws)
        schedules.append(dict(session=day, reference_schedule="compressed", reference_seconds=5,
                              candidate_schedule="regular", candidate_seconds=PRIMARY_SECONDS,
                              force_readings_each=125, fitted_pairs_each=122, **effect))
    return rates, schedules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    recordings = {}

    def session(s, day):
        if (s, day) not in recordings:
            recordings[s, day] = load_session(args.data, s, day, ELECTRODES)
        return recordings[s, day]

    folds = [("reference", 0, TRAIN, VALIDATION, TEST)]
    folds.extend(("grouped", i, *fold) for i, fold in enumerate(grouped_folds(), 1))
    selections, scores = [], []
    for protocol, fold_id, train, valid, test in folds:
        tag = dict(protocol=protocol, fold=fold_id)
        training, validation = [session(s, 1) for s in train], [session(s, 1) for s in valid]
        base, _ = select_decoder(training, validation, ELECTRODES)
        models, winner, grid = select_priors(base, training, validation)
        print(f"{protocol} {fold_id}: {winner} prior, strength {models[winner].strength:g}", flush=True)
        if protocol == "reference":
            reference_model = models[winner]
        for row in grid:
            selections.append(dict(**tag, train=" ".join(map(str, train)), validation=" ".join(map(str, valid)),
                                   test=" ".join(map(str, test)), **row))
        for subject in test:
            for day in (1, 2):
                scales = mvc_scales(args.data / "mvc_dataset" / f"subject{subject:02d}_session{day}")
                scores.extend(dict(**tag, subject=subject, session=day, **row)
                              for row in score_session(session(subject, day), scales, models, winner))
    rates, schedules = paired_summaries(scores)
    samples, volts = scheduled_measurements(session(18, 1)[0].force, PRIMARY_SECONDS, PRIMARY_HZ)
    reference_model.save(args.output / "calibrator.npz")
    write_measurements(args.output / "subject18_s1_t1_5hz.csv", samples, volts)
    save_csv(args.output / "selections.csv", selections)
    save_csv(args.output / "scores.csv", scores)
    save_csv(args.output / "paired.csv", rates)
    save_csv(args.output / "schedule.csv", schedules)
    for r in rates:
        if (r["calibration_s"], r["force_hz"]) == (PRIMARY_SECONDS, PRIMARY_HZ):
            print(f"Day {r['session']}: {r['candidate_rmse_pct_mvc']:.3f}% MVC, "
                  f"paired change {r['delta_points']:+.3f} [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}]")


if __name__ == "__main__":
    main()
