# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Compare the replay fit with the frozen population and original personal fit on the same trials."""

import argparse
from pathlib import Path

from cross_user_fir import SCORED, TEST, trial_metrics
from evaluate_sparse_calibration import PRIMARY_HZ, fit_pairs, sparse_pairs
from evaluate_wearable import BUDGETS, DATA, grouped_folds, load_session
from force_signal import FINGERS
from replay_model import DIRECTIONAL, RESULTS, fit_wearer
from reproduce_random import force_targets, mvc_scales
from result_io import save_csv
from sparse_calibration import CalibrationModel


def score_session(model, trials, scales):
    for seconds in BUDGETS:
        pairs = sparse_pairs(trials[0], seconds, PRIMARY_HZ)
        profiles = [("before_", model.base), ("original_fit_", fit_pairs(model, pairs)),
                    ("", fit_wearer(model, *pairs))]
        for trial_id, trial in enumerate(trials[1:], 2):
            measured = force_targets(trial.force, scales)[SCORED]
            scores = {}
            for prefix, profile in profiles:
                values = trial_metrics(profile.predict(trial.scored_x), trial.scored_v, measured, scales)
                for metric in ("rmse_pct_mvc", "mae_pct_mvc"):
                    scores[prefix + metric] = values[metric]
            for i, finger in enumerate(FINGERS):
                yield dict(test_trial=trial_id, calibration_s=seconds, fitted_pairs=len(pairs[1]),
                           test_windows=len(measured), finger=finger, **{k: v[i] for k, v in scores.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=DIRECTIONAL / "replay_scores.csv")
    args = parser.parse_args()
    folds = [("reference", 0, TEST, DIRECTIONAL / "calibrator.npz")]
    for fold, (_, _, test) in enumerate(grouped_folds(), 1):
        folds.append(("grouped", fold, test, RESULTS / "calibration_hybrid" / f"directional_{fold}.npz"))
    rows = []
    for protocol, fold, test, path in folds:
        model = CalibrationModel.load(path)
        for subject in test:
            for day in (1, 2):
                trials = load_session(args.data, subject, day, model.base.electrodes)
                scales = mvc_scales(args.data / "mvc_dataset" / f"subject{subject:02d}_session{day}")
                rows.extend(dict(protocol=protocol, fold=fold, subject=subject, session=day, **row)
                            for row in score_session(model, trials, scales))
    save_csv(args.output, rows)


if __name__ == "__main__":
    main()
