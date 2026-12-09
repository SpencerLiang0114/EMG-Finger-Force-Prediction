# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Evaluate ridge FIR with trial-grouped, nested penalty selection on the 200 paper folds."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import linalg

from compare_models import RIDGE_ALPHAS
from cross_user_fir import metrics
from reproduce_random import FINGERS, design_matrix, pca_from_training, session_trials
from result_io import save_csv
from within_subject_models import FIR_RESULTS, report_comparison


def ridge_weights(design, targets, alphas):
    # The dual Gram is smaller for the three-trial inner fits. Solve all five fingers together.
    gram = design @ design.T
    solutions = []
    for alpha in alphas:
        penalized = gram.copy(order="F")
        penalized.flat[::len(gram) + 1] += len(design) * alpha
        solutions.append(linalg.solve(penalized, targets, assume_a="pos", overwrite_a=True))
    return design.T @ np.column_stack(solutions)


def trial_predictions(features, targets, train, validation, alphas, *, intercept=False):
    pca = pca_from_training([features[i] for i in train])
    design = np.concatenate([design_matrix(features[i], *pca) for i in train])
    observed = np.concatenate([targets[i] for i in train])
    if intercept:
        x_mean, y_mean = design.mean(axis=0), observed.mean(axis=0)
        design -= x_mean
        observed -= y_mean
    weights = ridge_weights(design, observed, alphas)
    for i in validation:
        held = design_matrix(features[i], *pca)
        if intercept:
            held -= x_mean
        predicted = (held @ weights).reshape(len(held), len(alphas), len(FINGERS))
        yield i, predicted + y_mean if intercept else predicted


def score_ridge_session(features, targets, subject, session, *, intercept=False):
    ids = range(len(features))
    validation_errors = {outer: [] for outer in ids}
    # The same three training trials serve two inner folds, with opposite outer/validation roles.
    for train in combinations(ids, 3):
        held_out = sorted(set(ids).difference(train))
        for valid, prediction in trial_predictions(features, targets, train, held_out, RIDGE_ALPHAS,
                                                   intercept=intercept):
            outer, = set(held_out).difference([valid])
            rmse = np.sqrt(np.mean((prediction - targets[valid][:, None, :])**2, axis=0))
            validation_errors[outer].append(rmse.mean(axis=1))
    for outer in ids:
        errors = np.mean(validation_errors[outer], axis=0)
        alpha = RIDGE_ALPHAS[np.argmin(errors)]
        train = [i for i in ids if i != outer]
        (_, predicted), = trial_predictions(features, targets, train, [outer], [alpha], intercept=intercept)
        rmse, mae, r2 = metrics(predicted[:, 0], targets[outer])
        for i, finger in enumerate(FINGERS):
            yield dict(model="ridge_intercept" if intercept else "ridge", subject=subject,
                       session=session, test_trial=outer + 1,
                       finger=finger, n_windows=len(predicted), ridge_alpha=alpha,
                       rmse_pct_mvc=rmse[i], mae_pct_mvc=mae[i], r2=r2[i])


def paired_controls(rows):
    def scores(group):
        return {(int(r["subject"]), int(r["session"]), int(r["test_trial"]), r["finger"]):
                float(r["rmse_pct_mvc"]) for r in group}

    fitted = scores(rows)
    keys = [(s, day, t, f) for s in range(1, 21) for day in (1, 2) for t in range(1, 6) for f in FINGERS]
    draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
    for name, filename in (("ridge", "within_subject_ridge.csv"), ("transformer", "within_subject_models.csv")):
        with FIR_RESULTS.with_name(filename).open() as stream:
            reference = scores(r for r in csv.DictReader(stream) if r["model"] == name)
        if set(keys) != fitted.keys() or fitted.keys() != reference.keys():
            raise ValueError("Incomplete within-subject comparison")
        delta = np.array([fitted[k] - reference[k] for k in keys]).reshape(20, -1).mean(axis=1)
        lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        yield dict(reference=name, candidate="ridge_intercept", participants=20, improved=int((delta < 0).sum()),
                   delta_points=delta.mean(), ci95_low=lo, ci95_high=hi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--intercept", action="store_true", help="Fit an unpenalized intercept in each fit")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        name = "within_subject_ridge_intercept.csv" if args.intercept else "within_subject_ridge.csv"
        args.output = Path("results") / name
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for subject in range(1, 21):
        for session in (1, 2):
            features, targets = session_trials(args.data, subject, session)
            rows.extend(score_ridge_session(features, targets, subject, session, intercept=args.intercept))
            print(f"Scored ridge for subject {subject:02d}, session {session}.", flush=True)
    report_comparison(rows)
    save_csv(args.output, rows)
    if args.intercept:
        effects = list(paired_controls(rows))
        save_csv(args.output.with_name(f"{args.output.stem}_paired.csv"), effects)
        for r in effects:
            print(f"Intercept ridge minus {r['reference']}: {r['delta_points']:+.4f} MVC points "
                  f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}], {r['improved']}/20 improved.")


if __name__ == "__main__":
    main()
