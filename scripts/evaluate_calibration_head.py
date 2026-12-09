# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Compare the saved Mamba heads at zero and five seconds on the fixed participant splits."""

import argparse
from pathlib import Path

import numpy as np
import torch

from compare_models import held_out_trials, project, read_split
from cross_user_fir import TEST, VALIDATION
from evaluate_context_models import encode_split, held_out_mvc_targets, save_csv, score_fit
from reproduce_random import HISTORY
from train_calibration_head import CALIBRATION_SECONDS, HEAD_PENALTY, SEED, load_calibration_head
from train_context_models import MODEL_DIR, load_model


ORIGINAL_PENALTY = 10.0  # Previously selected for this checkpoint in context_selection.csv.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--output", type=Path, default=Path("results/calibration_head.csv"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    original, epoch, _ = load_model(MODEL_DIR, "mamba", HISTORY, SEED, device)
    heads = (("original", original, (HEAD_PENALTY, ORIGINAL_PENALTY)),
             ("five_second_prior", load_calibration_head(MODEL_DIR, device), (HEAD_PENALTY,)))
    with np.load(MODEL_DIR / "preprocessing.npz") as saved:
        pca = tuple(saved[k] for k in ("feature_mean", "feature_sd", "axes"))
        mean, sd = saved["target_mean"], saved["target_sd"]

    rows = []
    for split, subjects in (("validation", VALIDATION), ("test", TEST)):
        print(f"Scoring {split} participants {list(subjects)} on {device}.", flush=True)
        projected = project(read_split(args.data, subjects), pca)
        trials = held_out_trials(projected, subjects, HISTORY, budgets=(CALIBRATION_SECONDS,))
        inputs = {s: (x[:len(prefix[CALIBRATION_SECONDS])], prefix, other)
                  for s, (x, prefix, other) in trials.items()}
        targets = held_out_mvc_targets(args.data, projected, subjects)
        for name, model, penalties in heads:
            encoded = encode_split(inputs, model, mean, sd)
            metadata = dict(model="mamba", starting_head=name, context=HISTORY, seed=SEED, epoch=epoch, split=split)
            for penalty in penalties:
                scored = score_fit(encoded, targets, sd, {"head": penalty}, metadata)
                # Zero-shot predictions are identical at either penalty.
                group = [r for r in scored if penalty == HEAD_PENALTY or r["calibration_s"]]
                rows.extend(group)
                for seconds in sorted({r["calibration_s"] for r in group}):
                    condition = [r["rmse_pct_mvc"] for r in group if r["calibration_s"] == seconds]
                    setting = f", penalty {penalty:g}" if seconds else ""
                    print(f"  {name}, {seconds} s{setting}: {np.mean(condition):.4f} %MVC RMSE",
                          flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_csv(args.output, rows)
    print(f"Saved {len(rows)} trial–finger scores to {args.output}.", flush=True)


if __name__ == "__main__":
    main()
