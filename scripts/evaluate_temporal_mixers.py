# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0", "transformers==4.56.2"]
# ///
"""Compare causal convolution and selective state-space decoders on unseen HySER wearers."""

import argparse
import csv
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from calibration_hybrid import (BUDGETS, OUTPUT as REFERENCE, PersonalBranches, WearableTransformer,
                                head_update, neural_force, sparse_support)
from cross_user_fir import trial_metrics
from evaluate_calibration_hybrid import HEAD_PENALTIES, prepare
from evaluate_wearable import DATA, grouped_folds, load_session, time_updates
from force_signal import FINGERS
from reproduce_random import mvc_scales
from result_io import save_csv, save_npz
from sequence_models import ENDPOINT_MODELS, ForceRegressor, fit_sequence
from sparse_calibration import CalibrationModel
from wearable_decoder import ELECTRODES


OUTPUT = Path("results/temporal_mixers")
SEEDS = (17, 29)


def training_checkpoint(path, reference, trials, train, seed, device, models):
    # The released Transformer supplies the fold's training-only scales for the matched inputs and output.
    pairs = [(((t.scored_x - reference.rms_mean) / reference.rms_sd).astype(np.float32), t.scored_v)
             for person in train for t in trials(person, 1)]
    weights = {}
    for name in models:
        network, _ = fit_sequence(name, pairs, None, reference.target_mean, reference.target_sd, seed, device)
        weights.update({f"{name}.{k}": v.detach().cpu().numpy() for k, v in network.state_dict().items()})
        print(f"Trained {name}, seed {seed}, training participants {train}", flush=True)
    save_npz(path, train=train, seed=seed, **weights)


def load_encoder(path, reference, name, train, seed):
    network = ForceRegressor(name, len(ELECTRODES))
    with np.load(path) as data:
        if tuple(data["train"]) != train or int(data["seed"]) != seed:
            raise ValueError("Checkpoint does not match the requested participants and seed")
        prefix = name + "."
        network.load_state_dict({k[len(prefix):]: torch.from_numpy(data[k]) for k in data if k.startswith(prefix)})
    return replace(reference, network=network.eval())


def select_penalties(encoder, validation, tag):
    losses = {s: [] for s in BUDGETS if s}
    for trials in validation:
        query = encoder.encode(np.concatenate([t.scored_x for t in trials[1:]]))
        target = np.stack([t.scored_v for t in trials[1:]])
        for seconds in losses:
            support = sparse_support(encoder, trials[0], seconds)
            errors = []
            for penalty in HEAD_PENALTIES:
                delta = head_update(support, encoder.target_sd, penalty)
                residual = neural_force(query, delta).reshape(target.shape) - target
                errors.append(np.sqrt((residual**2).mean(axis=1)).mean())
            losses[seconds].append(errors)
    selected, rows = {0: 0.}, []
    for seconds, people in losses.items():
        means = np.mean(people, axis=0)
        selected[seconds] = HEAD_PENALTIES[np.argmin(means)]
        rows.extend(dict(**tag, calibration_s=seconds, penalty=p, validation_rmse_v=e,
                         selected=p == selected[seconds]) for p, e in zip(HEAD_PENALTIES, means, strict=True))
    return selected, rows


def score_case(case, branches, name, tag):
    linear, neural = branches.predict(case.query)
    predictions = {name: neural, name + "_blend": .5 * (linear + neural)}
    if name == "transformer":
        predictions["directional"] = linear
    for label, values in predictions.items():
        for t, (pred, volts, measured) in enumerate(zip(values.reshape(case.volts.shape), case.volts,
                                                         case.measured_pct, strict=True), 2):
            metrics = trial_metrics(pred, volts, measured, case.scales)
            for i, finger in enumerate(FINGERS):
                yield dict(**tag, model=label, test_trial=t, finger=finger, n_windows=len(pred),
                           rmse_pct_mvc=metrics["rmse_pct_mvc"][i], mae_pct_mvc=metrics["mae_pct_mvc"][i],
                           rmse_v=metrics["rmse_v"][i])


def packet_timings(data, encoder, branches, name):
    def blend(features):
        a, b = branches.predict(features)
        return .5 * (a + b)

    for label, predict in ((name, lambda x: neural_force(x, branches.delta)), (name + "_blend", blend)):
        profile = SimpleNamespace(electrodes=ELECTRODES, predict=predict)
        yield dict(model=label, **time_updates(data, profile, transform=encoder.encode))
    if name == "transformer":
        yield dict(model="directional", **time_updates(data, branches.directional))


def fold_encoders(args, fold, train, reference):
    for name in ("transformer", *ENDPOINT_MODELS, "mamba2"):
        if name == "transformer" and args.seed == 17:
            yield name, reference
        else:
            prefix = name + "_" if name in ("transformer", "mamba2") else "fold"
            path = args.output / f"{prefix}{fold}_seed{args.seed}.npz"
            yield name, load_encoder(path, reference, name, train, args.seed)


def score_fold(args, trials, fold, split, reference):
    train, valid, test = split
    ridge = CalibrationModel.load(REFERENCE / f"directional_{fold}.npz")
    scores, selections = [], []
    for name, encoder in fold_encoders(args, fold, train, reference):
        tag = dict(fold=fold, seed=args.seed)
        membership = {k: " ".join(map(str, group)) for k, group in zip(("train", "validation", "test"), split, strict=True)}
        penalties, grid = select_penalties(encoder, [trials(s, 1) for s in valid], dict(**tag, **membership, model=name))
        selections.extend(grid)
        for s in test:
            profiles = {}
            for day in (1, 2):
                scales = mvc_scales(args.data / "mvc_dataset" / f"subject{s:02d}_session{day}")
                case = prepare(encoder, trials(s, day), scales)
                for seconds in BUDGETS:
                    support = case.supports[seconds]
                    profile = PersonalBranches.fit(ridge, support, encoder.target_sd, penalties[seconds])
                    profiles[day, seconds] = profile, len(support.volts) if support else 0
                conditions = [(day, s) for s in BUDGETS]
                if day == 2:
                    conditions.append((1, 25))
                for source, seconds in conditions:
                    profile, n = profiles[source, seconds]
                    settings = dict(**tag, subject=s, session=day, calibration_s=seconds, fitted_pairs=n,
                                    calibration_day=source if seconds else 0)
                    scores.extend(score_case(case, profile, name, settings))
    return scores, selections


def time_fold(args, trials, fold, train, reference):
    ridge = CalibrationModel.load(REFERENCE / f"directional_{fold}.npz")
    with (args.output / f"selections_{args.seed}.csv").open() as stream:
        penalties = {r["model"]: float(r["penalty"]) for r in csv.DictReader(stream)
                     if int(r["fold"]) == fold and int(r["calibration_s"]) == 25 and r["selected"] == "True"}
    for name, encoder in fold_encoders(args, fold, train, reference):
        support = sparse_support(encoder, trials(18, 1)[0], 25)
        profile = PersonalBranches.fit(ridge, support, encoder.target_sd, penalties[name])
        for row in packet_timings(args.data, encoder, profile, name):
            yield dict(seed=args.seed, subject=18, session=1, test_trial=2, **row)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    @cache
    def trials(person, day):
        return load_session(args.data, person, day, ELECTRODES, ordered=True)

    scores, selections = [], []
    for fold, split in enumerate(grouped_folds(), 1):
        train, _, _ = split
        reference, recorded_train = WearableTransformer.load(REFERENCE / f"encoder_{fold}.npz")
        if recorded_train != train:
            raise ValueError("Reference encoder and current fold disagree")
        path = args.output / f"fold{fold}_seed{args.seed}.npz"
        if args.stage == "train-mamba2":
            training_checkpoint(args.output / f"mamba2_{fold}_seed{args.seed}.npz", reference,
                                trials, train, args.seed, args.device, ("mamba2",))
        elif args.stage == "train":
            training_checkpoint(path, reference, trials, train, args.seed, args.device, ENDPOINT_MODELS)
            if args.seed == 29:
                training_checkpoint(args.output / f"transformer_{fold}_seed29.npz", reference, trials,
                                    train, args.seed, args.device, ("transformer",))
        elif args.stage == "score":
            cells, grid = score_fold(args, trials, fold, split, reference)
            scores.extend(cells)
            selections.extend(grid)
            print(f"Scored both days of held-out fold {fold}, seed {args.seed}", flush=True)
        elif 18 in split[2]:
            save_csv(args.output / "latency.csv", list(time_fold(args, trials, fold, train, reference)))
    if scores:
        save_csv(args.output / f"scores_{args.seed}.csv", scores)
        save_csv(args.output / f"selections_{args.seed}.csv", selections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "train-mamba2", "score", "time"))
    parser.add_argument("--seed", type=int, choices=SEEDS, default=17)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args())
