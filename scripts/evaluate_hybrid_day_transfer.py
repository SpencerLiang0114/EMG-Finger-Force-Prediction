# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Recalibrate the committed within-person FIR–Transformer hybrid on a returning wearer's second day."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from cross_user_fir import SCORED, read_trial, trial_metrics
from evaluate_sparse_calibration import scheduled_measurements
from finger_hybrid import FIRTransformer, fir_fraction
from force_signal import FINGERS, HISTORY, WINDOW, windowed_force
from reproduce_random import (
    TRIM,
    force_targets,
    mvc_scales,
    percent_mvc,
    session_trials,
)
from result_io import save_csv
from scipy.optimize import lsq_linear
from sparse_calibration import match_windows

METHODS = ("offset", "affine", "branch_affine")
STRENGTHS = (.01, .1, 1., 10.)
BUDGETS = (5, 25)


def contributions(experts, features, table):
    fir, neural = experts.predict_experts(features)
    weight = fir_fraction(fir, neural, table)
    return np.stack((weight * fir, (1 - weight) * neural), axis=-1)


def fit_output_calibration(branches, target, sd, method, strength):
    """Return two nonnegative gains and an offset per finger in day-one %MVC units."""
    coefficients = np.ones((len(FINGERS), 3))
    if method == "offset":
        coefficients[:, 2] = (target - branches.sum(axis=-1)).mean(axis=0) / (1 + strength)
        return coefficients
    if method not in ("affine", "branch_affine"):
        raise ValueError("Unknown output calibration")
    x = branches if method == "branch_affine" else branches.sum(axis=-1, keepdims=True)
    prior = np.r_[np.ones(x.shape[-1]), 0.]
    ridge = np.sqrt(len(target) * strength)
    for f in range(len(FINGERS)):
        design = np.column_stack((x[:, f] / sd[f], np.ones(len(target))))
        fit = lsq_linear(np.vstack((design, ridge * np.eye(len(prior)))),
                         np.r_[target[:, f] / sd[f], ridge * prior],
                         bounds=(np.r_[np.zeros(len(prior) - 1), -np.inf], np.inf))
        if not fit.success:
            raise RuntimeError(f"Output calibration failed for {FINGERS[f]}")
        coefficients[f, :2] = fit.x[:-1]
        coefficients[f, 2] = sd[f] * fit.x[-1]
    return coefficients


def calibrated_volts(branches, coefficients, day_one_mvc):
    pct = (branches * coefficients[:, :2]).sum(axis=-1) + coefficients[:, 2]
    return pct * np.where(pct < 0, day_one_mvc[0], day_one_mvc[1]) / 100


@dataclass
class TransferCase:
    supports: dict
    query: np.ndarray
    target_v: np.ndarray
    target_pct: np.ndarray
    day_one_mvc: np.ndarray
    day_two_mvc: np.ndarray
    sd: np.ndarray


def prepare(root, subject, table, device):
    training, targets = session_trials(root, subject, 1)
    experts = FIRTransformer.fit(zip(training, targets, strict=True), device=device)
    sd = np.concatenate(targets).std(axis=0, ddof=1)
    sd[sd == 0] = 1.
    day_one, day_two = (mvc_scales(root / "mvc_dataset" / f"subject{subject:02d}_session{d}") for d in (1, 2))
    features, force = read_trial(root, subject, 1, session=2)
    base = contributions(experts, features, table)
    ends = (np.arange(len(base)) + HISTORY) * WINDOW
    support = {}
    for budget in BUDGETS:
        samples, volts = scheduled_measurements(force, budget, 5)
        x, y = match_windows(ends, base, samples, volts)
        support[budget] = x, percent_mvc(y, day_one)
    branches, volts, pct = [], [], []
    for t in range(2, 6):
        features, raw = read_trial(root, subject, t, session=2)
        branches.append(contributions(experts, features[TRIM:-TRIM], table))
        volts.append(windowed_force(raw)[SCORED])
        pct.append(force_targets(raw, day_two)[SCORED])
    return TransferCase(support, np.stack(branches), np.stack(volts), np.stack(pct), day_one, day_two, sd)


def predict(case, method, budget, strength):
    coefficients = (np.tile([1., 1., 0.], (len(FINGERS), 1)) if method == "frozen" else
                    fit_output_calibration(*case.supports[budget], case.sd, method, strength))
    return calibrated_volts(case.query, coefficients, case.day_one_mvc)


def transfer_comparisons(rows):
    subjects = sorted({int(r["subject"]) for r in rows})
    by_method = {}
    for r in rows:
        key = int(r["calibration_s"]), r["method"]
        if key not in by_method:
            by_method[key] = np.full((len(subjects), 4, len(FINGERS)), np.nan)
        by_method[key][subjects.index(int(r["subject"])), int(r["test_trial"]) - 2,
                       FINGERS.index(r["finger"])] = float(r["rmse_pct_mvc"])
    if any(not np.isfinite(x).all() for x in by_method.values()):
        raise ValueError("Incomplete paired transfer scores")
    draws = np.random.default_rng(17).integers(len(subjects), size=(20000, len(subjects)))
    for seconds in BUDGETS:
        comparisons = [((0, "frozen"), m) for m in METHODS] + [((seconds, "affine"), "branch_affine")]
        for ref, method in comparisons:
            a, b = (by_method[key].mean(axis=1) for key in (ref, (seconds, method)))
            for finger, before, after in zip((*FINGERS, "all"), np.column_stack((a, a.mean(axis=1))).T,
                                             np.column_stack((b, b.mean(axis=1))).T, strict=True):
                delta = after - before
                lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                yield {
                    "calibration_s": seconds, "reference": ref[1], "candidate": method, "finger": finger,
                    "reference_rmse": before.mean(), "candidate_rmse": after.mean(), "delta_points": delta.mean(),
                    "ci95_low": lo, "ci95_high": hi, "participants": len(subjects),
                    "participants_improved": int((delta < 0).sum()),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--output", type=Path, default=Path("results/calibration_hybrid"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(Path(__file__).resolve().parents[1] / "results/within_subject_hybrid/gates.npz") as gates:
        table = gates["fixed_table"]
        train = tuple(gates["fixed_train_subjects"])
    test = tuple(s for s in range(1, 21) if s not in train)
    development = [prepare(args.data, s, table, device) for s in train]
    selections, chosen = [], {}
    for seconds in BUDGETS:
        for method in METHODS:
            grid = {}
            for strength in STRENGTHS:
                errors = []
                for case in development:
                    v = predict(case, method, seconds, strength)
                    errors.append(np.sqrt(((percent_mvc(v, case.day_two_mvc) - case.target_pct)**2).mean(axis=1)))
                grid[strength] = np.mean(errors)
            chosen[seconds, method] = min(grid, key=grid.get)
            selections.extend({
                "calibration_s": seconds, "method": method, "strength": k,
                "selected": k == chosen[seconds, method], "development_rmse_pct_mvc": v,
            } for k, v in grid.items())
    save_csv(args.output / "transfer_selections.csv", selections)
    scores = []
    for s in test:
        case = prepare(args.data, s, table, device)
        for seconds, method in [(0, "frozen"), *chosen]:
            estimates = predict(case, method, seconds, chosen.get((seconds, method), 0))
            for t, (v, y, pct) in enumerate(zip(estimates, case.target_v, case.target_pct, strict=True), 2):
                metrics = trial_metrics(v, y, pct, case.day_two_mvc)
                for f, finger in enumerate(FINGERS):
                    scores.append(dict(subject=s, session=2, test_trial=t, calibration_s=seconds, method=method,
                                       readings=seconds * 5, pairs=len(case.supports[seconds][0]) if seconds else 0,
                                       finger=finger, n_windows=len(y), **{k: a[f] for k, a in metrics.items()}))
        print(f"Scored returning wearer {s}.", flush=True)
    save_csv(args.output / "transfer_scores.csv", scores)
    save_csv(args.output / "transfer_paired.csv", list(transfer_comparisons(scores)))


if __name__ == "__main__":
    main()
