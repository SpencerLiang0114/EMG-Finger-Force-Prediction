# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Fit the prespecified cross-user contexts using only training and validation subjects."""

import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from compare_models import SEEDS, base_error, held_out_trials, project, read_split, scored_histories
from cross_user_fir import SCORED, TRAIN, VALIDATION
from reproduce_random import pca_from_training, windowed_force
from sequence_models import ForceRegressor, fit_sequence, predict_force


CONTEXTS = (21, 50, 100)
NETWORKS = ("mamba", "transformer")
MODEL_DIR = Path("results/context_models")


def checkpoint_path(directory, name, context, seed):
    return directory / f"{name}_{context}_{seed}.pt"


def load_model(directory, name, context, seed, device):
    record = torch.load(checkpoint_path(directory, name, context, seed), map_location="cpu", weights_only=True)
    if (record["model"], record["context"], record["seed"]) != (name, context, seed):
        raise ValueError("Checkpoint metadata and requested configuration differ")
    model = ForceRegressor(name, record["components"], context)
    model.load_state_dict(record["weights"])
    return model.to(device).eval(), record["epoch"], record["validation_rmse_v"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--output", type=Path, default=MODEL_DIR)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--resume", action="store_true", help="Reuse completed fits in this output directory")
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        staging = Path(temp)
        print("Reading training participants 01–14.", flush=True)
        features = read_split(args.data, TRAIN)
        preprocessing = directory / "preprocessing.npz"
        reuse_pca = args.resume and preprocessing.exists()
        if reuse_pca:
            with np.load(preprocessing) as saved:
                pca = tuple(saved[k] for k in ("feature_mean", "feature_sd", "axes"))
                saved_mean, saved_sd = saved["target_mean"], saved["target_sd"]
        else:
            if args.resume and any(directory.glob("*.pt")):
                raise ValueError("Resuming saved weights requires their preprocessing.npz")
            pca = pca_from_training([emg for emg, _ in features.values()])
        projected = project(features, pca)
        del features
        trials = [(tokens, windowed_force(raw)[SCORED]) for tokens, raw in projected.values()]
        targets = np.concatenate([y for _, y in trials])
        mean, sd = targets.mean(axis=0), targets.std(axis=0, ddof=1)
        if reuse_pca:
            if not (np.allclose(mean, saved_mean, atol=1e-12, rtol=0)
                    and np.allclose(sd, saved_sd, atol=1e-12, rtol=0)):
                raise ValueError("Training target scales differ from the saved checkpoint set")
            mean, sd = saved_mean, saved_sd
        else:
            np.savez(staging / preprocessing.name, feature_mean=pca[0], feature_sd=pca[1],
                     axes=pca[2], target_mean=mean, target_sd=sd)
            (staging / preprocessing.name).replace(preprocessing)

        validation = project(read_split(args.data, VALIDATION), pca)
        for context in CONTEXTS:
            train = [(scored_histories(tokens, context), y) for tokens, y in trials]
            validate = partial(base_error, held_out_trials(validation, VALIDATION, context))
            for seed in SEEDS:
                for name in NETWORKS:
                    path = checkpoint_path(directory, name, context, seed)
                    if args.resume and path.exists():
                        load_model(directory, name, context, seed, "cpu")
                        continue
                    print(f"Fitting {name}, {context} tokens, seed {seed} on {device}.", flush=True)
                    model, epoch = fit_sequence(name, train, validate, mean, sd, seed, device)
                    score = validate(partial(predict_force, model, mean, sd))
                    torch.save(dict(model=name, context=context, seed=seed, epoch=epoch,
                                    components=pca[2].shape[1], validation_rmse_v=score,
                                    weights=model.cpu().state_dict()), staging / path.name)
                    (staging / path.name).replace(path)
                    print(f"Saved {path.name}, epoch {epoch}, validation {score:.6f} V.", flush=True)


if __name__ == "__main__":
    main()
