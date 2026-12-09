# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Fit the frozen directional decoder on matched Random and prescribed HySER recordings."""

import argparse
from functools import cache
from pathlib import Path

import numpy as np

from evaluate_sparse_calibration import PRIMARY_HZ, fit_pairs, scheduled_measurements, sparse_pairs
from evaluate_wearable import DATA, grouped_folds, load_session
from force_signal import EMG_HZ, FINGERS, FORCE_HZ
from recording_io import read_volts
from reproduce_random import mvc_scales, percent_mvc
from result_io import save_csv
from sparse_calibration import match_windows
from wearable_decoder import ELECTRODES, EMGStream
from wearable_experiments import RESULTS, fixed_model, frozen_settings, paired_rows, trial_scores


# Recorded cues and offsets are fixed for all wearers and days. Each fit uses one continuous clip.
TASKS = {25: (("thumb", "1dof", "finger1", 0), ("all_together", "ndof", "combination15", 0),
              ("three_together", "ndof", "combination11", 0), ("opposed_pair", "ndof", "combination10", 0)),
         5: (("extension_phase", "ndof", "combination15", 5), ("flexion_phase", "ndof", "combination15", 10),
             ("opposed_phase", "ndof", "combination10", 5))}


def prescribed_pairs(root, wearer, task, movement, start, seconds):
    directory = root / f"{task}_dataset" / wearer
    emg = read_volts(directory / f"{task}_raw_{movement}_sample1", EMG_HZ, len(ELECTRODES),
                     names=ELECTRODES, start=start * EMG_HZ, stop=(start + seconds) * EMG_HZ)
    force = read_volts(directory / f"{task}_force_{movement}_sample1", FORCE_HZ, len(FINGERS),
                       start=start * FORCE_HZ, stop=(start + seconds) * FORCE_HZ)
    ends, x = EMGStream().push(emg, 0)
    return match_windows(ends, x, *scheduled_measurements(force, seconds, PRIMARY_HZ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=RESULTS / "guided_calibration")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    @cache
    def random_session(person, day):
        return load_session(args.data, person, day, ELECTRODES)

    scores, coverage = [], []
    for fold, split in enumerate(grouped_folds(), 1):
        train, _, test = split
        model = fixed_model([random_session(p, 1) for p in train], frozen_settings(fold, split))
        for person in test:
            for day in (1, 2):
                wearer = f"subject{person:02d}_session{day}"
                trials = random_session(person, day)
                scales = mvc_scales(args.data / "mvc_dataset" / wearer)
                for seconds, tasks in TASKS.items():
                    arms = {"random": sparse_pairs(trials[0], seconds, PRIMARY_HZ)}
                    for name, task, movement, start in tasks:
                        arms[name] = prescribed_pairs(args.data, wearer, task, movement, start, seconds)
                    for arm, pairs in arms.items():
                        x, y = pairs
                        if len(x) != seconds * PRIMARY_HZ - 3 or len(x) != len(y):
                            raise ValueError(f"Unmatched calibration budget for {wearer}, {arm}")
                        tag = dict(fold=fold, subject=person, session=day, calibration_s=seconds,
                                   arm=arm, force_readings=seconds * PRIMARY_HZ, fitted_pairs=len(x))
                        profile = fit_pairs(model, pairs)
                        pct = percent_mvc(y, scales)
                        with_index = np.corrcoef(y.T)[1]
                        for f, finger in enumerate(FINGERS):
                            coverage.append(dict(**tag, finger=finger, min_v=y[:, f].min(), max_v=y[:, f].max(),
                                                 min_pct_mvc=pct[:, f].min(), max_pct_mvc=pct[:, f].max(),
                                                 mean_pct_mvc=pct[:, f].mean(), corr_with_index=with_index[f]))
                        for t, trial in enumerate(trials[1:], 2):
                            metrics = trial_scores(profile, trial, scales)
                            for f, finger in enumerate(FINGERS):
                                scores.append(dict(**tag, test_trial=t, finger=finger, test_windows=len(trial.scored_v),
                                                   rmse_pct_mvc=metrics["rmse_pct_mvc"][f], rmse_v=metrics["rmse_v"][f]))
        print(f"Scored matched calibration recordings for fold {fold}.", flush=True)
    comparisons = [((day, seconds, "random"), (day, seconds, arm))
                   for day in (1, 2) for seconds, tasks in TASKS.items() for arm, *_ in tasks]
    effects = list(paired_rows(scores, ("session", "calibration_s", "arm"), comparisons))
    save_csv(args.output / "scores.csv", scores)
    save_csv(args.output / "coverage.csv", coverage)
    save_csv(args.output / "paired.csv", effects)


if __name__ == "__main__":
    main()
