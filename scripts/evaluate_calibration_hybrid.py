# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Compare sparse calibration and fusion rules on both days of the 16-electrode wearer benchmark."""

import argparse
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np
import torch
from calibration_hybrid import (
    BUDGETS,
    GATES,
    OUTPUT,
    UPDATE_RULES,
    Features,
    PersonalBranches,
    WearableTransformer,
    gate_weights,
    head_update,
    mix_force,
    neural_force,
    sparse_support,
)
from cross_user_fir import SCORED, trial_metrics
from evaluate_wearable import DATA, grouped_folds, load_session
from finger_hybrid import fit_tables, trial_moments
from force_signal import FINGERS
from reproduce_random import force_targets, mvc_scales, percent_mvc
from result_io import save_csv, save_npz
from scipy.optimize import nnls
from wearable_decoder import ELECTRODES, pool_histories
from wearable_experiments import fixed_model, frozen_settings

HEAD_PENALTIES = (1., 10., 100., 1000.)
GAIN_PENALTIES = (.001, .01, .1, 1.)


@dataclass
class Case:
    supports: dict
    query: Features
    volts: np.ndarray
    measured_pct: np.ndarray
    scales: np.ndarray


def prepare(encoder, trials, scales):
    query = encoder.encode(np.concatenate([t.scored_x for t in trials[1:]]))
    return Case({s: sparse_support(encoder, trials[0], s) for s in BUDGETS}, query,
                np.stack([t.scored_v for t in trials[1:]]),
                np.stack([force_targets(t.force, scales)[SCORED] for t in trials[1:]]), scales)


def gain_profile(base, support, strength, sd):
    """Two nonnegative gains per finger, with the original validation-tuned prior around one."""
    if support is None:
        return base
    x = (support.features.pooled - base.mean) / base.scale
    flex, ext = np.hsplit(np.maximum(x @ base.weights + base.bias, 0.), 2)
    design = np.stack((-flex, ext), axis=-1) / sd[None, :, None]
    target = support.volts / sd
    prior = np.sqrt(len(x) * strength)
    gains = np.array([nnls(np.vstack((design[:, f], prior * np.eye(2))),
                           np.r_[target[:, f], prior, prior])[0] for f in range(len(FINGERS))]).T.ravel()
    return replace(base, weights=base.weights * gains, bias=base.bias * gains)


def validation_branches(case, seconds, model, sd):
    support = case.supports[seconds]
    profile = PersonalBranches.fit(model, support, sd, HEAD_PENALTIES[0])
    shape = case.volts.shape
    linear = profile.directional.predict(case.query.pooled).reshape(shape)
    heads = {p: neural_force(case.query, head_update(support, sd, p)).reshape(shape)
             for p in (HEAD_PENALTIES if seconds else (0.,))}
    gains = {p: gain_profile(model.base, support, p, sd).predict(case.query.pooled).reshape(shape)
             for p in (GAIN_PENALTIES if seconds else (0.,))}
    return linear, heads, gains


def penalty_errors(cases, candidates, people, branch):
    options = candidates[people[0]][branch]
    return {p: np.mean([np.sqrt(((candidates[s][branch][p] - cases[s].volts)**2).mean(axis=1))
                        for s in people]) for p in options}


def learn_rules(cases, candidates, people, penalty, sd):
    scale = 10. / sd
    measured = np.concatenate([cases[s].volts for s in people]) * scale
    linear = np.concatenate([candidates[s][0] for s in people]) * scale
    neural = np.concatenate([candidates[s][1][penalty] for s in people]) * scale
    shared, finger, amplitude = fit_tables(trial_moments(measured, linear, neural, adaptive=False),
                                          trial_moments(measured, linear, neural, adaptive=True))
    return {"shared": shared, "finger": finger, "amplitude": amplitude}


def select_update_size(cases, candidates, penalty, base, seconds, tag):
    """Choose how much of the equal blend's personal correction to retain, on validation wearers only."""
    grid = np.linspace(0., 1., 5) if seconds else np.array([0.])
    errors = []
    for s, case in cases.items():
        linear, heads, _ = candidates[s]
        full = .5 * (linear + heads[penalty])
        initial = .5 * (base.predict(case.query.pooled) + case.query.base).reshape(full.shape)
        per_weight = []
        for w in grid:
            v = initial + w * (full - initial)
            per_weight.append(np.sqrt(((percent_mvc(v, case.scales) - case.measured_pct)**2).mean(axis=1)).mean(axis=0))
        errors.append(per_weight)
    mean = np.mean(errors, axis=0)
    shared, finger = grid[np.argmin(mean.mean(axis=1))], grid[np.argmin(mean, axis=0)]
    log = []
    for label, values, chosen in zip(("hand", *FINGERS), np.column_stack((mean.mean(axis=1), mean)).T,
                                     np.r_[shared, finger], strict=True):
        log.extend(dict(**tag, calibration_s=seconds, stage=f"update_{label}", option=w, selected=w == chosen,
                        validation_rmse=error, unit="%MVC") for w, error in zip(grid, values, strict=True))
    return shared, finger, log


def select_rules(cases, seconds, model, sd, tag):
    people = tuple(cases)
    candidates = {s: validation_branches(case, seconds, model, sd) for s, case in cases.items()}
    losses = {name: [] for name in GATES}
    for holdout in people:
        train = [s for s in people if s != holdout]
        errors = penalty_errors(cases, candidates, train, 1)
        penalty = min(errors, key=errors.get)
        rules = learn_rules(cases, candidates, train, penalty, sd)
        case = cases[holdout]
        linear, heads, _ = candidates[holdout]
        for name in GATES:
            w = gate_weights(name, rules, model, case.supports[seconds], sd, penalty)
            estimate = mix_force(linear, heads[penalty], w, sd)
            error = percent_mvc(estimate, case.scales) - case.measured_pct
            losses[name].append(np.sqrt((error**2).mean(axis=1)).mean())
    best_gate = min(GATES, key=lambda name: np.mean(losses[name]))
    heads = penalty_errors(cases, candidates, people, 1)
    gains = penalty_errors(cases, candidates, people, 2)
    penalty, gain_penalty = min(heads, key=heads.get), min(gains, key=gains.get)
    log = []
    for stage, grid, best, unit in (("head_penalty", heads, penalty, "V"), ("gain_penalty", gains, gain_penalty, "V"),
                                    ("gate", {k: np.mean(v) for k, v in losses.items()}, best_gate, "%MVC")):
        log.extend(dict(**tag, calibration_s=seconds, stage=stage, option=k, selected=(k == best),
                        validation_rmse=v, unit=unit) for k, v in grid.items())
    update, by_finger, update_log = select_update_size(cases, candidates, penalty, model.base, seconds, tag)
    return dict(**learn_rules(cases, candidates, people, penalty, sd), selected=best_gate,
                head_penalty=penalty, gain_penalty=gain_penalty, update_shared=update, update_finger=by_finger), log + update_log


def score_case(case, settings, model, encoder, tag):
    scores, fractions = [], []
    for seconds, rules in settings.items():
        support = case.supports[seconds]
        n = 0 if support is None else len(support.volts)
        sd, penalty = encoder.target_sd, rules["head_penalty"]
        branches = PersonalBranches.fit(model, support, sd, penalty)
        linear, neural = (p.reshape(case.volts.shape) for p in branches.predict(case.query))
        predictions = {}
        for name in GATES:
            w = gate_weights(name, rules, model, support, sd, penalty)
            predictions[name] = mix_force(linear, neural, w, sd)
            if name == "personal":
                fractions.extend(dict(**tag, calibration_s=seconds, finger=f, validation_fraction=prior,
                                      personal_fraction=weight)
                                 for f, prior, weight in zip(FINGERS, rules["finger"], w, strict=True))
        predictions["selected"] = predictions[rules["selected"]]
        initial = .5 * (model.base.predict(case.query.pooled) + case.query.base).reshape(case.volts.shape)
        for name in UPDATE_RULES:
            amount = .5 if name == "half_update" else rules[name]
            predictions[name] = initial + amount * (predictions["equal"] - initial)
        gains = gain_profile(model.base, support, rules["gain_penalty"], sd)
        predictions["gain_only"] = gains.predict(case.query.pooled).reshape(case.volts.shape)
        for name, estimate in predictions.items():
            for t, (pred, y, measured) in enumerate(zip(estimate, case.volts, case.measured_pct, strict=True), 2):
                metrics = trial_metrics(pred, y, measured, case.scales)
                for f, finger in enumerate(FINGERS):
                    scores.append(dict(**tag, model=name, calibration_s=seconds, readings=seconds * 5, pairs=n,
                                       test_trial=t, finger=finger, n_windows=len(y),
                                       **{k: v[f] for k, v in metrics.items()}))
    return scores, fractions


def paired_results(rows):
    """Compare matched wearer means over their four held-out trials at each budget."""
    models = (*GATES, "selected", "gain_only", *UPDATE_RULES)
    errors = {k: np.full((20, 4, len(FINGERS)), np.nan) for k in
              ((d, s, m) for d in (1, 2) for s in BUDGETS for m in models)}
    for r in rows:
        cell = errors[r["session"], r["calibration_s"], r["model"]]
        cell[r["subject"] - 1, r["test_trial"] - 2, FINGERS.index(r["finger"])] = r["rmse_pct_mvc"]
    if any(not np.isfinite(x).all() for x in errors.values()):
        raise ValueError("Incomplete scores for a participant, trial or finger")
    draws = np.random.default_rng(17).integers(20, size=(20000, 20))
    for day in (1, 2):
        for seconds in BUDGETS:
            comparisons = [(seconds, "directional", m) for m in models if m != "directional"]
            comparisons += [(seconds, m, "selected") for m in models if m not in ("selected", "directional")]
            comparisons += [(seconds, "finger", "personal")]
            comparisons += [(seconds, ref, method) for method in UPDATE_RULES for ref in ("equal", "gain_only")]
            comparisons += [(seconds, "update_shared", "update_finger")]
            if seconds:
                comparisons += [(0, m, m) for m in ("directional", "transformer", "selected", "personal", *UPDATE_RULES)]
            for ref_seconds, reference, model in comparisons:
                a = errors[day, ref_seconds, reference].mean(axis=1)
                b = errors[day, seconds, model].mean(axis=1)
                for finger, before, after in zip((*FINGERS, "all"), np.column_stack((a, a.mean(axis=1))).T,
                                                 np.column_stack((b, b.mean(axis=1))).T, strict=True):
                    delta = after - before
                    lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                    yield {
                        "session": day, "calibration_s": seconds, "reference_s": ref_seconds,
                        "reference": reference, "candidate": model, "finger": finger,
                        "reference_rmse": before.mean(), "candidate_rmse": after.mean(),
                        "delta_points": delta.mean(), "ci95_low": lo, "ci95_high": hi,
                        "participants_improved": int((delta < 0).sum()),
                        "worst_subject": int(np.argmax(delta) + 1), "worst_delta": delta.max(),
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    @cache
    def session(person, day):
        return load_session(args.data, person, day, ELECTRODES, ordered=True)

    def case(person, day, encoder):
        scales = mvc_scales(args.data / "mvc_dataset" / f"subject{person:02d}_session{day}")
        return prepare(encoder, session(person, day), scales)

    frozen, selections = [], []
    for fold, split in enumerate(grouped_folds(), 1):
        train, valid, test = split
        encoder, recorded_train = WearableTransformer.load(args.output / f"encoder_{fold}.npz", args.device)
        if recorded_train != train:
            raise ValueError("Encoder training subjects differ from this fold")
        training = [[t._replace(features=pool_histories(t.features)) for t in session(s, 1)] for s in train]
        model = fixed_model(training, frozen_settings(fold, split))
        cases = {s: case(s, 1, encoder) for s in valid}
        tag = dict(fold=fold, **{k: " ".join(map(str, v)) for k, v in zip(("train", "validation", "test"), split, strict=True)})
        settings = {}
        for seconds in BUDGETS:
            settings[seconds], grid = select_rules(cases, seconds, model, encoder.target_sd, tag)
            selections.extend(grid)
        model.save(args.output / f"directional_{fold}.npz")
        save_npz(args.output / f"gates_{fold}.npz", budgets=BUDGETS,
                 **{key: [settings[s][key] for s in BUDGETS] for key in settings[0]})
        frozen.append((fold, test, encoder, model, settings))
        print(f"Selected calibration rules for fold {fold}.", flush=True)
    save_csv(args.output / "selections.csv", selections)
    scores, fractions = [], []
    for fold, test, encoder, model, settings in frozen:
        for s in test:
            for day in (1, 2):
                rows, weights = score_case(case(s, day, encoder), settings, model, encoder,
                                           {"fold": fold, "subject": s, "session": day})
                scores.extend(rows)
                fractions.extend(weights)
        print(f"Scored held-out wearers {test} on both days.", flush=True)
    save_csv(args.output / "scores.csv", scores)
    save_csv(args.output / "personal_weights.csv", fractions)
    save_csv(args.output / "paired.csv", list(paired_results(scores)))


if __name__ == "__main__":
    main()
