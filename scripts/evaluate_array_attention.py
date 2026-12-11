# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Measure per-finger array attention on unseen HySER wearers after 25 s of sparse calibration."""

import argparse
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
from scipy import linalg

from array_attention import (ArrayFeatures, array_features, electrode_groups, fit_gate, gate_design,
                             gated_heads, signed_force)
from cross_user_fir import SCORED, trial_metrics
from evaluate_directional_calibration import (OPPOSITE_PENALTY, STRENGTHS, direction_penalties,
                                               fit_population_heads, validation_error)
from evaluate_sparse_calibration import PRIMARY_HZ, PRIMARY_SECONDS, scheduled_measurements, sparse_pairs
from evaluate_wearable import ALPHAS, DATA, grouped_folds, load_session
from force_signal import FINGERS, HISTORY, WINDOW
from reproduce_random import force_targets, mvc_scales
from result_io import save_csv, save_npz
from sparse_calibration import guarded_blocks, match_windows
from wearable_decoder import DENSE_ELECTRODES, ELECTRODES, GRIDS, ForceDecoder


OUTPUT = Path("results/array_attention")
# (input-dependent, separate weights per finger, mixed electrode groups)
GATES = {"static_finger": (False, True, False), "dynamic_hand": (True, False, False),
         "dynamic_finger": (True, True, False), "dynamic_mixed": (True, True, True)}


def personal_profile(base, pairs, strength):
    """Solve the published directional ridge update in the space of the 122 calibration readings."""
    features, volts = pairs
    z = np.column_stack(((features - base.mean) / base.scale, np.ones(len(volts))))
    prior = np.vstack((base.weights, base.bias))
    residual = base.targets(volts) - z @ prior
    changes = []
    for mask, rhs in zip(direction_penalties(base.electrodes, OPPOSITE_PENALTY),
                         np.hsplit(residual, 2), strict=True):
        projected = z.T / mask[:, None]
        gram = z @ projected
        gram.flat[::len(gram) + 1] += len(z) * strength
        changes.append(projected @ linalg.solve(gram, rhs, assume_a="pos"))
    updated = prior + np.column_stack(changes)
    return replace(base, weights=updated[:-1], bias=updated[-1])


def choose_base(training, validation, electrodes):
    x = np.concatenate([t.scored_x for trials in training for t in trials])
    y = np.concatenate([t.scored_v for trials in training for t in trials])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    base = ForceDecoder(electrodes, mean, scale, np.zeros((len(mean), len(FINGERS))), np.zeros(len(FINGERS)), 1.)
    supports = [sparse_pairs(trials[0], PRIMARY_SECONDS, PRIMARY_HZ) for trials in validation]
    choices = []
    for _, alpha, model, _precision in fit_population_heads(base, x, y, (("anatomical", OPPOSITE_PENALTY),), ALPHAS):
        for strength in STRENGTHS:
            error = validation_error(supports, validation, lambda p: personal_profile(model, p, strength).predict)
            choices.append((error, alpha, strength, model))
    error, alpha, strength, model = min(choices, key=lambda c: c[0])
    return model, strength, y.std(axis=0), dict(alpha=alpha, strength=strength, validation_rmse_v=error)


def fit_gates(base, strength, scale, validation):
    all_coef = {}
    for mixed in (False, True):
        groups = electrode_groups(base.electrodes, mixed=mixed)
        parts, labels = [], []
        for trials in validation:
            model = personal_profile(base, sparse_pairs(trials[0], PRIMARY_SECONDS, PRIMARY_HZ), strength)
            for trial in trials[1:]:
                parts.append(array_features(model, trial.scored_x[::4], groups))
                labels.append(trial.scored_v[::4])
        features = ArrayFeatures(*(np.concatenate(values) for values in zip(*parts, strict=True)))
        for name, (dynamic, per_finger, use_mixed) in GATES.items():
            if use_mixed == mixed:
                all_coef[name] = fit_gate(features, np.concatenate(labels), scale, dynamic=dynamic, per_finger=per_finger)
    return all_coef


def personal_gates(base, trial, strength, scale):
    """Learn from out-of-fit predictions inside the same 25 s used to calibrate the heads."""
    samples, volts = scheduled_measurements(trial.force, PRIMARY_SECONDS, PRIMARY_HZ)
    ends = (np.arange(len(trial.features)) + HISTORY) * WINDOW
    ids, volts = match_windows(ends, np.arange(len(ends)), samples, volts)
    x = trial.features[ids]
    groups = electrode_groups(base.electrodes)
    parts, labels = [], []
    for train, held in guarded_blocks(ends[ids]):
        profile = personal_profile(base, (x[train], volts[train]), strength)
        parts.append(array_features(profile, x[held], groups))
        labels.append(volts[held])
    features = ArrayFeatures(*(np.concatenate(values) for values in zip(*parts, strict=True)))
    return {name: fit_gate(features, np.concatenate(labels), scale, dynamic=True, per_finger=per_finger)
            for name, per_finger in (("personal_hand", False), ("personal_finger", True))}


def score_session(trials, scales, base, strength, scale, coefficients, tag):
    model = personal_profile(base, sparse_pairs(trials[0], PRIMARY_SECONDS, PRIMARY_HZ), strength)
    personal = personal_gates(base, trials[0], strength, scale)
    scores, weights = [], []
    for t, trial in enumerate(trials[1:], 2):
        predictions = {"baseline": model.predict(trial.scored_x)}
        for mixed in (False, True):
            groups = electrode_groups(base.electrodes, mixed=mixed)
            features = array_features(model, trial.scored_x, groups)
            if not mixed:
                total = features.bias + features.contribution.sum(axis=-1)
                np.testing.assert_allclose(signed_force(total), predictions["baseline"], atol=1e-12)
                for name, coef in personal.items():
                    heads, _ = gated_heads(gate_design(features, True), features, coef)
                    predictions[name] = signed_force(heads)
                for g, grid in enumerate(GRIDS):
                    predictions[f"omit_{grid}"] = signed_force(total - features.contribution[..., g])
            for name, (dynamic, _, use_mixed) in GATES.items():
                if mixed != use_mixed:
                    continue
                heads, shares = gated_heads(gate_design(features, dynamic), features, coefficients[name])
                predictions[name] = signed_force(heads)
                if name == "dynamic_finger":
                    for f, finger in enumerate(FINGERS):
                        weights.append(dict(**tag, test_trial=t, finger=finger,
                                            **dict(zip(GRIDS, shares[:, f].mean(axis=0), strict=True))))
        target = force_targets(trial.force, scales)[SCORED]
        for name, estimate in predictions.items():
            metrics = trial_metrics(estimate, trial.scored_v, target, scales)
            for f, finger in enumerate(FINGERS):
                scores.append(dict(**tag, test_trial=t, finger=finger, method=name,
                                   **{key: values[f] for key, values in metrics.items()}))
    return scores, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    @cache
    def dense(subject, day):
        return load_session(args.data, subject, day, DENSE_ELECTRODES)

    sites = [DENSE_ELECTRODES.index(name) for name in ELECTRODES]
    columns = np.concatenate([np.array(sites) + k * len(DENSE_ELECTRODES) for k in range(3)])

    @cache
    def sessions(subject, day, layout):
        trials = dense(subject, day)
        if layout == DENSE_ELECTRODES:
            return trials
        return [t._replace(features=t.features[:, columns]) for t in trials]

    fitted, selections, gates = [], [], {}
    for fold, (train, valid, test) in enumerate(grouped_folds(), 1):
        for layout in (ELECTRODES, DENSE_ELECTRODES):
            tag = dict(channels=len(layout), fold=fold)
            print(f"Fitting day-one heads and gates: {tag}", flush=True)
            training, validation = [[sessions(s, 1, layout) for s in split] for split in (train, valid)]
            base, strength, scale, selection = choose_base(training, validation, layout)
            coefs = fit_gates(base, strength, scale, validation)
            fitted.append((tag, test, base, strength, scale, coefs))
            gates.update({f"ch{len(layout)}_fold{fold}_{name}": value for name, value in coefs.items()})
            selections.append(dict(**tag, **selection, train=" ".join(map(str, train)),
                                   validation=" ".join(map(str, valid)), test=" ".join(map(str, test))))
    save_csv(args.output / "selections.csv", selections)
    save_npz(args.output / "gates.npz", **gates)
    scores, weights = [], []
    for tag, test, base, strength, scale, coefs in fitted:
        print(f"Scoring both days: {tag}", flush=True)
        for s in test:
            for day in (1, 2):
                scales = mvc_scales(args.data / "mvc_dataset" / f"subject{s:02d}_session{day}")
                rows, shares = score_session(sessions(s, day, base.electrodes), scales, base, strength, scale, coefs,
                                             dict(**tag, subject=s, session=day))
                scores.extend(rows)
                weights.extend(shares)
    save_csv(args.output / "scores.csv", scores)
    save_csv(args.output / "shares.csv", weights)


if __name__ == "__main__":
    main()
