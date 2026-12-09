# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0"]
# ///
"""Compare three-bin, full-history ridge and causal convolutional wearable decoders."""

import argparse
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cross_user_fir import SCORED, trial_metrics
from evaluate_directional_calibration import STRENGTHS, validation_error
from evaluate_sparse_calibration import PRIMARY_HZ, fit_pairs, sparse_pairs
from evaluate_wearable import ALPHAS, DATA, grouped_folds, load_session, time_updates
from force_events import force_response
from force_signal import FINGERS, HISTORY
from reproduce_random import force_targets, mvc_scales, percent_mvc
from result_io import save_csv
from sparse_calibration import CalibrationModel
from wearable_decoder import ELECTRODES, pool_histories
from wearable_experiments import (PRIOR_PAIRS, RESULTS, anatomical_heads, calibrated, fixed_model,
                                  frozen_settings, paired_rows)


MODELS = ("three_bins", "ordered_ridge", "temporal_conv")
BUDGETS = (0, 5, 25)


class TemporalConv(nn.Module):
    """Three learned 21-tap filters per site. The ordering matches the anatomical ridge head."""

    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        sites = len(ELECTRODES)
        self.conv = nn.Conv1d(sites, 3 * sites, HISTORY, groups=sites)
        self.activation = nn.GELU()

    def forward(self, x):
        x = ((x - self.mean) / self.scale).transpose(1, 2)
        filtered = self.activation(self.conv(x)).reshape(len(x), len(ELECTRODES), 3)
        return filtered.transpose(1, 2).reshape(len(x), -1)


def train_encoder(training):
    x = np.concatenate([t.scored_x for trials in training for t in trials]).astype(np.float32)
    v = np.concatenate([t.scored_v for trials in training for t in trials])
    y = np.column_stack((np.maximum(-v, 0), np.maximum(v, 0)))
    y = (y - y.mean(axis=0)) / np.maximum(y.std(axis=0), 1e-12)
    torch.manual_seed(17)
    encoder = TemporalConv(x[:, -1].mean(axis=0), np.maximum(x[:, -1].std(axis=0), 1e-12))
    net = nn.Sequential(encoder, nn.Linear(3 * len(ELECTRODES), y.shape[1]))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    x, y = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    # Visit one in five overlapping endpoints each epoch, rotating the offset across epochs.
    for epoch in range(15):
        ids = torch.arange(epoch % 5, len(x), 5)
        for batch in ids[torch.randperm(len(ids))].split(256):
            optimizer.zero_grad()
            (net(x[batch]) - y[batch]).square().mean().backward()
            optimizer.step()
    return encoder.eval()


@torch.inference_mode()
def conv_features(encoder, x):
    batches = torch.from_numpy(np.array(x, dtype=np.float32, order="C")).split(256)
    return torch.cat([encoder(batch) for batch in batches]).numpy().astype(float)


def select_head(training, validation):
    supports = [sparse_pairs(trials[0], 25, PRIMARY_HZ) for trials in validation]
    best, choices = None, []
    for _, alpha, base, precision in anatomical_heads(training, ALPHAS):
        for strength in STRENGTHS:
            model = CalibrationModel(base, precision, strength, PRIOR_PAIRS)
            error = validation_error(supports, validation, lambda pairs: fit_pairs(model, pairs).predict)
            choices.append(dict(population_alpha=alpha, strength=strength, validation_rmse_v=error))
            if best is None or error < best[0]:
                best = error, model, choices[-1]
    for row in choices:
        row["selected"] = row is best[2]
    return best[1], choices


def score(trials, model, scales, tag):
    for seconds in BUDGETS:
        pairs = sparse_pairs(trials[0], seconds, PRIMARY_HZ) if seconds else None
        profile = fit_pairs(model, pairs) if seconds else model.base
        for t, trial in enumerate(trials[1:], 2):
            predicted = profile.predict(trial.scored_x)
            actual = force_targets(trial.force, scales)[SCORED]
            pct = percent_mvc(predicted, scales)
            metrics = trial_metrics(predicted, trial.scored_v, actual, scales)
            hand_at_rest = (np.abs(actual) <= 2).all(axis=1)
            hand_rest_force = np.abs(pct[hand_at_rest]).sum(axis=0)
            for f, finger in enumerate(FINGERS):
                yield dict(**tag, calibration_s=seconds, force_readings=seconds * PRIMARY_HZ,
                           fitted_pairs=len(pairs[0]) if seconds else 0, test_trial=t, finger=finger,
                           test_windows=len(actual), rmse_pct_mvc=metrics["rmse_pct_mvc"][f],
                           rmse_v=metrics["rmse_v"][f], hand_rest_windows=int(hand_at_rest.sum()),
                           hand_rest_abs_sum_pct_mvc=hand_rest_force[f], **force_response(actual[:, f], pct[:, f]))


def cohort_response(scores):
    groups = defaultdict(list)
    for row in scores:
        groups[row["session"], row["calibration_s"], row["model"]].append(row)
    for (day, seconds, name), group in groups.items():
        totals = {k: sum(r[k] for r in group) for k in ("rest_windows", "rest_abs_sum_pct_mvc", "hand_rest_windows",
                  "hand_rest_abs_sum_pct_mvc", "onsets", "detected_onsets", "delay_sum_ms", "peak_attenuation_sum_pct_mvc")}
        rest, onsets, matched = (totals[k] for k in ("rest_windows", "onsets", "detected_onsets"))
        hand_rest = totals["hand_rest_windows"]
        yield dict(session=day, calibration_s=seconds, model=name, rmse_pct_mvc=np.mean([r["rmse_pct_mvc"] for r in group]),
                   rest_windows=rest, false_force_at_rest_pct_mvc=totals["rest_abs_sum_pct_mvc"] / rest,
                   hand_rest_frames=hand_rest // len(FINGERS),
                   false_force_at_hand_rest_pct_mvc=totals["hand_rest_abs_sum_pct_mvc"] / hand_rest if hand_rest else np.nan,
                   onsets=onsets, detected_onsets=matched, detected_pct=100 * matched / onsets,
                   mean_matched_delay_ms=totals["delay_sum_ms"] / matched,
                   mean_peak_attenuation_points=totals["peak_attenuation_sum_pct_mvc"] / onsets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=RESULTS / "wearable_temporal")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    @cache
    def ordered(person, day):
        return load_session(args.data, person, day, ELECTRODES, ordered=True)

    scores, selections, timings = [], [], []
    for fold, split in enumerate(grouped_folds(), 1):
        train, valid, test = split
        encoder = train_encoder([ordered(p, 1) for p in train])
        transforms = (pool_histories, lambda x: x.reshape(len(x), -1), lambda x: conv_features(encoder, x))
        for name, transform in zip(MODELS, transforms, strict=True):
            def session(person, day):
                return [t._replace(features=transform(t.features)) for t in ordered(person, day)]

            training = [session(p, 1) for p in train]
            if name == "three_bins":
                model = fixed_model(training, frozen_settings(fold, split))
            else:
                model, grid = select_head(training, [session(p, 1) for p in valid])
                selections.extend(dict(fold=fold, model=name, **row) for row in grid)
            for person in test:
                for day in (1, 2):
                    scales = mvc_scales(args.data / "mvc_dataset" / f"subject{person:02d}_session{day}")
                    tag = dict(fold=fold, subject=person, session=day, model=name)
                    scores.extend(score(session(person, day), model, scales, tag))
            if 18 in test:
                profile = calibrated(model, session(18, 1)[0], 25)
                timing = time_updates(args.data, profile, transform=None if name == "three_bins" else transform)
                timings.append(dict(model=name, subject=18, session=1, test_trial=2, **timing))
            print(f"Scored {name} in fold {fold}.", flush=True)
    comparisons = [((day, seconds, reference), (day, seconds, candidate)) for day in (1, 2)
                   for seconds in BUDGETS for reference, candidate in
                   ((MODELS[0], MODELS[1]), (MODELS[0], MODELS[2]), (MODELS[1], MODELS[2]))]
    save_csv(args.output / "selections.csv", selections)
    save_csv(args.output / "scores.csv", scores)
    save_csv(args.output / "response.csv", list(cohort_response(scores)))
    save_csv(args.output / "latency.csv", timings)
    save_csv(args.output / "paired.csv", list(paired_rows(scores, ("session", "calibration_s", "model"), comparisons)))


if __name__ == "__main__":
    main()
