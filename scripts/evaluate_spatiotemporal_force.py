# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Fit and evaluate the spatial/temporal ablations on participant-disjoint HySER folds."""

import argparse
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import torch

from calibration_hybrid import (
    OUTPUT as REFERENCE, PersonalBranches, WearableTransformer, head_update, neural_force, sparse_support,
)
from cross_user_fir import SCORED, trial_metrics
from evaluate_calibration_hybrid import HEAD_PENALTIES
from evaluate_wearable import DATA, grouped_folds, load_session
from force_signal import FINGERS
from reproduce_random import force_targets, mvc_scales
from result_io import save_csv, save_npz
from sequence_models import fit_sequence
from sparse_calibration import CalibrationModel
from spatiotemporal_force import MODELS, SELECTIVE_MODELS, GridForceRegressor, SpatialSelectiveRegressor
from wearable_decoder import ELECTRODES


OUTPUT = Path("results/spatiotemporal_force")
SEEDS = (17, 29)


def query(encoder, trials):
    return encoder.encode(np.concatenate([t.scored_x for t in trials[1:]]))


def select_penalty(encoder, validation):
    errors = []
    for trials in validation:
        support = sparse_support(encoder, trials[0], 25)
        features = query(encoder, trials)
        actual = np.stack([t.scored_v for t in trials[1:]])
        losses = []
        for p in HEAD_PENALTIES:
            predicted = neural_force(features, head_update(support, encoder.target_sd, p))
            losses.append(np.sqrt(((predicted.reshape(actual.shape) - actual)**2).mean(axis=1)).mean())
        errors.append(losses)
    return np.mean(errors, axis=0)


def score(encoder, trials, scales, penalty, ridge, tag):
    features = query(encoder, trials)
    for seconds in (0, 25):
        support = sparse_support(encoder, trials[0], seconds)
        branches = PersonalBranches.fit(ridge, support, encoder.target_sd, penalty)
        linear, neural = branches.predict(features)
        predictions = {"neural": neural, "equal_blend": (linear + neural) / 2}
        offset = 0
        for t, trial in enumerate(trials[1:], 2):
            measured = force_targets(trial.force, scales)[SCORED]
            length = len(measured)
            for output, values in predictions.items():
                pred = values[offset:offset + length]
                metrics = trial_metrics(pred, trial.scored_v, measured, scales)
                for i, finger in enumerate(FINGERS):
                    yield dict(**tag, readout=output, calibration_s=seconds, pairs=len(support.volts) if support else 0,
                               test_trial=t, finger=finger, n_windows=length,
                               rmse_pct_mvc=metrics["rmse_pct_mvc"][i], mae_pct_mvc=metrics["mae_pct_mvc"][i])
            offset += length


def run_fold(args, fold, split, family):
    train, valid, test = split
    reference, membership = WearableTransformer.load(REFERENCE / f"encoder_{fold}.npz")
    ridge = CalibrationModel.load(REFERENCE / f"directional_{fold}.npz")
    if membership != train:
        raise ValueError("Reference scaler and training fold disagree")

    @cache
    def sessions(person, day):
        return load_session(args.data, person, day, ELECTRODES, ordered=True)

    pairs = [] if args.score_only else [
        (((t.scored_x - reference.rms_mean) / reference.rms_sd).astype(np.float32), t.scored_v)
        for person in train for t in sessions(person, 1)]
    if family == "factorial":
        models, factory = MODELS, GridForceRegressor
    else:
        models, factory = SELECTIVE_MODELS, SpatialSelectiveRegressor
    for seed in args.seeds:
        stem = ("selective_" if family == "selective" else "") + f"fold{fold}_seed{seed}"
        path = args.output / f"{stem}.npz"
        saved, selections, scores = {}, [], []
        for name in models:
            if args.score_only:
                network = factory(name, len(ELECTRODES))
                with np.load(path) as weights:
                    if (tuple(weights["train"]) != train or int(weights["seed"]) != seed
                            or tuple(weights["electrodes"]) != ELECTRODES):
                        raise ValueError("Saved weights do not match this run")
                    network.load_state_dict({k: torch.from_numpy(weights[f"{name}.{k}"]) for k in network.state_dict()})
            else:
                network, _ = fit_sequence(name, pairs, None, reference.target_mean, reference.target_sd,
                                          seed, args.device, model_factory=factory)
                saved.update({f"{name}.{k}": v.detach().cpu().numpy() for k, v in network.state_dict().items()})
            encoder = replace(reference, network=network.cpu().eval())
            losses = select_penalty(encoder, [sessions(s, 1) for s in valid])
            best = HEAD_PENALTIES[int(losses.argmin())]
            tag = dict(fold=fold, seed=seed, model=name)
            count = sum(p.numel() for p in network.parameters())
            selections.extend(dict(**tag, parameters=count, train=" ".join(map(str, train)),
                                   validation=" ".join(map(str, valid)), test=" ".join(map(str, test)),
                                   penalty=p, validation_rmse_v=e, selected=p == best)
                              for p, e in zip(HEAD_PENALTIES, losses, strict=True))
            for person in test:
                for day in (1, 2):
                    scales = mvc_scales(args.data / "mvc_dataset" / f"subject{person:02d}_session{day}")
                    scores.extend(score(encoder, sessions(person, day), scales, best, ridge,
                                        dict(**tag, subject=person, session=day)))
            print(f"Completed {stem} {name}", flush=True)
        if saved:
            save_npz(path, seed=seed, train=train, electrodes=ELECTRODES, **saved)
        save_csv(args.output / f"{stem}_scores.csv", scores)
        save_csv(args.output / f"{stem}_selection.csv", selections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--folds", type=int, choices=range(1, 6), nargs="+", default=range(1, 6))
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--family", choices=("factorial", "selective", "both"), default="both")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    for fold, split in enumerate(grouped_folds(), 1):
        if fold in args.folds:
            for family in (("factorial", "selective") if args.family == "both" else (args.family,)):
                run_fold(args, fold, split, family)
