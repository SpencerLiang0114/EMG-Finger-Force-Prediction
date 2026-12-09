# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Fit a shared Mamba output head for zero-shot and five-second calibrated prediction."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import torch

from compare_models import histories, project, read_split
from cross_user_fir import SCORED, TRAIN, calibration_target
from evaluate_context_models import encode_windows
from reproduce_random import HISTORY, windowed_force
from train_context_models import MODEL_DIR, load_model


SEED = 17
CALIBRATION_SECONDS = 5
HEAD_PENALTY = 100.0
HEAD_FILE = "mamba_21_17_5s_prior.pt"


def load_calibration_head(directory=MODEL_DIR, device="cpu"):
    """Load the five-finger predictor with the learned starting head for calibration."""
    model, _, _ = load_model(directory, "mamba", HISTORY, SEED, device)
    record = torch.load(directory / HEAD_FILE, map_location="cpu", weights_only=True)
    model.head[1].load_state_dict(record["weights"])
    return model


class TrialTerms(NamedTuple):
    gram: np.ndarray
    cross: np.ndarray
    prior_map: np.ndarray
    local_update: np.ndarray


def trial_terms(model, tokens, raw_force, mean, sd):
    states, base = encode_windows(model, histories(tokens, trim=0, context=HISTORY), mean, sd)
    design = np.column_stack((states, np.ones(len(states))))

    prefix = calibration_target(raw_force, CALIBRATION_SECONDS, HISTORY)
    support = design[:len(prefix)]
    residual = (prefix - base[:len(prefix)]) / sd
    penalty = HEAD_PENALTY * np.eye(design.shape[1])
    # For a shared head change D, the ridge-adapted change is local_update + prior_map @ D.
    system = support.T @ support + penalty
    solution = np.linalg.solve(system, np.column_stack((support.T @ residual, penalty)))
    local_update, prior_map = np.hsplit(solution, [residual.shape[1]])

    # Encoded row zero ends at force window HISTORY - 1.
    rows = slice(SCORED.start - (HISTORY - 1), SCORED.stop)
    inputs = design[rows]
    residual = (windowed_force(raw_force)[SCORED] - base[rows]) / sd
    return TrialTerms(inputs.T @ inputs, inputs.T @ residual, prior_map, local_update)


def fit_shared_head(root, model, pca, mean, sd):
    head = model.head[1]
    gram = np.eye(head.in_features + 1)  # Unit ridge penalty toward the original head.
    cross = np.zeros((len(gram), head.out_features))
    for subject in TRAIN:
        trials = project(read_split(root, [subject]), pca)
        terms = [trial_terms(model, tokens, force, mean, sd) for tokens, force in trials.values()]
        subject_gram = sum(trial.gram for trial in terms)
        subject_cross = sum(trial.cross for trial in terms)
        for trial in terms:
            # One recording supplies the calibration prefix. The other four train the shared head.
            other_gram = subject_gram - trial.gram
            other_cross = subject_cross - trial.cross
            mapped_gram = trial.prior_map.T @ other_gram
            gram += other_gram + mapped_gram @ trial.prior_map
            cross += other_cross + trial.prior_map.T @ (other_cross - other_gram @ trial.local_update)
        print(f"Accumulated five calibration prefixes for training participant {subject:02d}.", flush=True)

    change = torch.from_numpy(np.linalg.solve(gram, cross)).to(dtype=head.weight.dtype)
    return {"weight": head.weight.detach().cpu() + change[:-1].T,
            "bias": head.bias.detach().cpu() + change[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, epoch, _ = load_model(MODEL_DIR, "mamba", HISTORY, SEED, device)
    print(f"Encoding training recordings on {device}.", flush=True)
    with np.load(MODEL_DIR / "preprocessing.npz") as saved:
        pca = tuple(saved[k] for k in ("feature_mean", "feature_sd", "axes"))
        weights = fit_shared_head(args.data, model, pca, saved["target_mean"], saved["target_sd"])

    path = MODEL_DIR / HEAD_FILE
    with TemporaryDirectory(dir=MODEL_DIR) as staging:
        pending = Path(staging) / path.name
        torch.save(dict(weights=weights, model="mamba", context=HISTORY, seed=SEED, base_epoch=epoch,
                        subjects=list(TRAIN), session=1, calibration_s=CALIBRATION_SECONDS,
                        head_penalty=HEAD_PENALTY), pending)
        pending.replace(path)
    print(f"Saved {path}.", flush=True)


if __name__ == "__main__":
    main()
