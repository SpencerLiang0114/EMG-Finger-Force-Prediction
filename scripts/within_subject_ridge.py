# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Evaluate ridge FIR with trial-grouped, nested penalty selection on the 200 paper folds."""

import argparse
import csv
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import linalg

from compare_models import RIDGE_ALPHAS
from cross_user_fir import metrics
from reproduce_random import FINGERS, design_matrix, pca_from_training, session_trials
from within_subject_models import report_comparison


def ridge_weights(design, targets, alphas):
    # The dual Gram is smaller for the three-trial inner fits. Solve all five fingers together.
    gram = design @ design.T
    solutions = []
    for alpha in alphas:
        penalized = gram.copy(order="F")
        penalized.flat[::len(gram) + 1] += len(design) * alpha
        solutions.append(linalg.solve(penalized, targets, assume_a="pos", overwrite_a=True))
    return design.T @ np.column_stack(solutions)


def trial_predictions(features, targets, train, validation, alphas):
    pca = pca_from_training([features[i] for i in train])
    design = np.concatenate([design_matrix(features[i], *pca) for i in train])
    observed = np.concatenate([targets[i] for i in train])
    weights = ridge_weights(design, observed, alphas)
    for i in validation:
        predicted = design_matrix(features[i], *pca) @ weights
        yield i, predicted.reshape(len(predicted), len(alphas), len(FINGERS))


def score_ridge_session(features, targets, subject, session):
    ids = range(len(features))
    validation_errors = {outer: [] for outer in ids}
    # The same three training trials serve two inner folds, with opposite outer/validation roles.
    for train in combinations(ids, 3):
        held_out = sorted(set(ids).difference(train))
        for valid, prediction in trial_predictions(features, targets, train, held_out, RIDGE_ALPHAS):
            outer, = set(held_out).difference([valid])
            rmse = np.sqrt(np.mean((prediction - targets[valid][:, None, :])**2, axis=0))
            validation_errors[outer].append(rmse.mean(axis=1))
    for outer in ids:
        errors = np.mean(validation_errors[outer], axis=0)
        alpha = RIDGE_ALPHAS[np.argmin(errors)]
        train = [i for i in ids if i != outer]
        (_, predicted), = trial_predictions(features, targets, train, [outer], [alpha])
        rmse, mae, r2 = metrics(predicted[:, 0], targets[outer])
        for i, finger in enumerate(FINGERS):
            yield dict(model="ridge", subject=subject, session=session, test_trial=outer + 1,
                       finger=finger, n_windows=len(predicted), ridge_alpha=alpha,
                       rmse_pct_mvc=rmse[i], mae_pct_mvc=mae[i], r2=r2[i])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--output", type=Path, default=Path("results/within_subject_ridge.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for subject in range(1, 21):
        for session in (1, 2):
            features, targets = session_trials(args.data, subject, session)
            rows.extend(score_ridge_session(features, targets, subject, session))
            print(f"Scored ridge for subject {subject:02d}, session {session}.", flush=True)
    report_comparison(rows)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        pending = Path(staging) / args.output.name
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(args.output)


if __name__ == "__main__":
    main()
