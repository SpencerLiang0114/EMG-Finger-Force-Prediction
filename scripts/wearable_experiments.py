"""Shared fold, calibration and scoring routines for the wearable follow-up experiments."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from cross_user_fir import SCORED, trial_metrics
from evaluate_directional_calibration import OPPOSITE_PENALTY, fit_population_heads
from evaluate_sparse_calibration import PRIMARY_HZ, fit_pairs, paired_comparison, sparse_pairs
from force_signal import FINGERS
from reproduce_random import force_targets
from sparse_calibration import CalibrationModel
from wearable_decoder import ELECTRODES, ForceDecoder


RESULTS = Path(__file__).resolve().parents[1] / "results"
PRIOR_PAIRS = 122


def frozen_settings(fold, split):
    with (RESULTS / "directional_calibration/selections.csv").open() as stream:
        row, = (r for r in csv.DictReader(stream) if r["protocol"] == "grouped" and int(r["fold"]) == fold
                and r["method"] == "anatomical" and r["selected"] == "True")
    if tuple(tuple(map(int, row[k].split())) for k in ("train", "validation", "test")) != split:
        raise ValueError("Participant split differs from the saved calibration selection")
    return float(row["population_alpha"]), float(row["strength"])


def anatomical_heads(training, alphas, *, masking=False):
    x = np.concatenate([t.scored_x for trials in training for t in trials])
    y = np.concatenate([t.scored_v for trials in training for t in trials])
    if masking:
        # Each clean training example has one equally weighted, randomly disconnected counterpart.
        masked = x.copy().reshape(len(x), -1, len(ELECTRODES))
        site = np.random.default_rng(17).integers(len(ELECTRODES), size=len(x))
        masked[np.arange(len(x)), :, site] = 0
        x = np.concatenate((x, masked.reshape(x.shape)))
        y = np.concatenate((y, y))
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    base = ForceDecoder(ELECTRODES, mean, scale, np.zeros((len(mean), len(FINGERS))),
                        np.zeros(len(FINGERS)), 1.0)
    yield from fit_population_heads(base, x, y, (("anatomical", OPPOSITE_PENALTY),), alphas)


def fixed_model(training, settings, *, masking=False):
    alpha, strength = settings
    (_, _, base, precision), = anatomical_heads(training, [alpha], masking=masking)
    return CalibrationModel(base, precision, strength, PRIOR_PAIRS)


def calibrated(model, trial, seconds):
    return fit_pairs(model, sparse_pairs(trial, seconds, PRIMARY_HZ)) if seconds else model.base


def trial_scores(profile, trial, scales):
    predicted = profile.predict(trial.scored_x)
    actual = force_targets(trial.force, scales)[SCORED]
    return trial_metrics(predicted, trial.scored_v, actual, scales)


def paired_rows(scores, group_keys, comparisons):
    cells = defaultdict(dict)
    for r in scores:
        group = tuple(r[k] for k in group_keys)
        key = r["subject"], r["test_trial"], r["finger"]
        if key in cells[group]:
            raise ValueError(f"Duplicate trial score for {group}, {key}")
        cells[group][key] = r["rmse_pct_mvc"]
    draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
    for reference, candidate in comparisons:
        yield dict(zip(group_keys[:-1], candidate[:-1], strict=True), reference=reference[-1],
                   candidate=candidate[-1], **paired_comparison(cells[reference], cells[candidate], draws))
