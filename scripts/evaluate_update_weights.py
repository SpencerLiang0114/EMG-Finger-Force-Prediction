# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Compare coarse, fine and continuously learned calibration weights on frozen hybrid branches."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from calibration_hybrid import OUTPUT, PersonalBranches, WearableTransformer, adapt_update, wearer_update_moments
from evaluate_calibration_hybrid import prepare
from evaluate_sparse_calibration import paired_comparison
from evaluate_wearable import BUDGETS, DATA, grouped_folds, load_session
from force_signal import FINGERS
from reproduce_random import mvc_scales, percent_mvc
from result_io import save_csv
from sparse_calibration import CalibrationModel
from wearable_decoder import ELECTRODES

GRID = np.linspace(0., 1., 101)


@dataclass
class UpdateCase:
    initial: np.ndarray
    correction: np.ndarray
    measured: np.ndarray
    scales: np.ndarray
    moments: tuple

    def rmse(self, alpha):
        predicted = percent_mvc(self.initial + alpha * self.correction, self.scales)
        return np.sqrt(((predicted - self.measured)**2).mean(axis=1))


def update_cases(trials, scales, encoder, model, penalties):
    case = prepare(encoder, trials, scales)
    shape = case.measured_pct.shape
    initial = .5 * (model.base.predict(case.query.pooled) + case.query.base).reshape(shape)
    result = {}
    for seconds in BUDGETS:
        support, penalty = case.supports[seconds], penalties[seconds]
        branches = PersonalBranches.fit(model, support, encoder.target_sd, penalty)
        linear, neural = branches.predict(case.query)
        correction = .5 * (linear + neural).reshape(shape) - initial
        moments = wearer_update_moments(model, support, encoder.target_sd, penalty)
        result[seconds] = UpdateCase(initial, correction, case.measured_pct, scales, moments)
    return result


def recordings(root, subject, day, encoder, model, penalties, *, rotate=False):
    trials = load_session(root, subject, day, ELECTRODES, ordered=True)
    scales = mvc_scales(root / "mvc_dataset" / f"subject{subject:02d}_session{day}")
    for i in range(len(trials) if rotate else 1):
        yield update_cases([trials[i], *trials[:i], *trials[i + 1:]], scales, encoder, model, penalties)


def refine(loss, index, grid_loss):
    """Refine around the best grid point, retaining it if it wins (including both boundaries)."""
    bounds = (GRID[max(0, index - 1)], GRID[min(len(GRID) - 1, index + 1)])
    fit = minimize_scalar(loss, bounds=bounds, method="bounded", options={"xatol": 1e-7})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x if fit.fun < grid_loss else GRID[index]


def fit_prior(cases, curves):
    curve = curves.mean(axis=0)
    fine = curve.argmin(axis=0)
    weights = []
    for f, index in enumerate(fine):
        def loss(alpha):
            return np.mean([case.rmse(alpha)[:, f].mean() for case in cases])
        weights.append(refine(loss, index, curve[index, f]))
    return np.array(weights)


def grid_curves(cases):
    # Each wearer and trial has equal weight, as in the original coarse-grid selection.
    return np.array([[case.rmse(alpha).mean(axis=0) for alpha in GRID] for case in cases])


def fit_rules(cases):
    curves = grid_curves(cases)
    mean = curves.mean(axis=0)
    coarse = GRID[::25][mean[::25].argmin(axis=0)]
    fine = GRID[mean.argmin(axis=0)]
    prior = fit_prior(cases, curves)
    # Estimate the value of a new wearer's trial-1 evidence using priors fitted to the other three.
    omitted = []
    for i, case in enumerate(cases):
        others = [c for j, c in enumerate(cases) if j != i]
        omitted.append(fit_prior(others, np.delete(curves, i, axis=0)))

    def loss(mix):
        return np.mean([case.rmse(adapt_update(p, case.moments, mix)).mean()
                        for case, p in zip(cases, omitted, strict=True)])

    errors = [loss(mix) for mix in GRID]
    best = np.argmin(errors)
    return coarse, fine, prior, refine(loss, best, errors[best])


def comparisons(scores):
    cells = defaultdict(dict)
    for r in scores:
        key = r["subject"], r["test_trial"], r["finger"]
        cells[r["session"], r["calibration_s"], r["method"]][key] = r["rmse_pct_mvc"]
    draws = np.random.default_rng(17).integers(20, size=(20000, 20))
    methods = ("full", "update_finger", "update_grid01", "update_continuous", "update_adaptive", "update_rotated")
    for method in methods:
        groups = [cells[d, s, method] for d in (1, 2) for s in BUDGETS]
        cells["both", "both", method] = {k: np.mean([g[k] for g in groups]) for k in groups[0]}
    rows = []
    for (day, seconds, method), candidate in cells.items():
        if method == "update_finger":
            continue
        reference = cells[day, seconds, "update_finger"]
        rows.append(dict(session=day, calibration_s=seconds, reference="update_finger", candidate=method,
                         **paired_comparison(reference, candidate, draws)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--models", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    weights, scores = [], []
    for fold, (train, valid, test) in enumerate(grouped_folds(), 1):
        encoder, recorded_train = WearableTransformer.load(args.models / f"encoder_{fold}.npz")
        if recorded_train != train:
            raise ValueError("Encoder training subjects differ from the calibration fold")
        model = CalibrationModel.load(args.models / f"directional_{fold}.npz")
        with np.load(args.models / f"gates_{fold}.npz") as gates:
            penalties = dict(zip(gates["budgets"], gates["head_penalty"], strict=True))
            original = dict(zip(gates["budgets"], gates["update_finger"], strict=True))
        validation = [list(recordings(args.data, s, 1, encoder, model, penalties, rotate=True)) for s in valid]
        rules = {}
        for seconds in BUDGETS:
            coarse, fine, prior, mix = fit_rules([wearer[0][seconds] for wearer in validation])
            np.testing.assert_array_equal(coarse, original[seconds])
            rotations = [case[seconds] for wearer in validation for case in wearer]
            rotated = fit_prior(rotations, grid_curves(rotations))
            rules[seconds] = coarse, fine, prior, mix, rotated
            for i, f in enumerate(FINGERS):
                weights.append(dict(fold=fold, calibration_s=seconds, finger=f, update_finger=coarse[i],
                                    update_grid01=fine[i], update_continuous=prior[i], wearer_mix=mix,
                                    update_rotated=rotated[i]))
        for s in test:
            for day in (1, 2):
                cases, = recordings(args.data, s, day, encoder, model, penalties)
                for seconds, case in cases.items():
                    coarse, fine, prior, mix, rotated = rules[seconds]
                    methods = dict(full=np.ones_like(prior), update_finger=coarse, update_grid01=fine,
                                   update_continuous=prior, update_adaptive=adapt_update(prior, case.moments, mix),
                                   update_rotated=rotated)
                    for method, alpha in methods.items():
                        for t, errors in enumerate(case.rmse(alpha), 2):
                            for f, w, rmse in zip(FINGERS, alpha, errors, strict=True):
                                scores.append(dict(fold=fold, subject=s, session=day, calibration_s=seconds,
                                                   test_trial=t, finger=f, method=method, alpha=w, rmse_pct_mvc=rmse))
        print(f"Completed fold {fold}, held-out wearers {test}.", flush=True)
    save_csv(args.output / "update_weights.csv", weights)
    save_csv(args.output / "update_scores.csv", scores)
    save_csv(args.output / "update_paired.csv", comparisons(scores))


if __name__ == "__main__":
    main()
