# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Export the paper FIR and Transformer predictions for the replay app's held-out trial."""

from pathlib import Path

import numpy as np
from scipy import linalg
import torch

from compare_models import histories, project
from force_signal import EMG_HZ, HISTORY, WINDOW
from reproduce_random import TRIM, design_matrix, pca_from_training, session_trials
from result_io import save_npz
from sequence_models import fit_sequence, predict_force


def main():
    root = Path(__file__).resolve().parents[1]
    subject, session, trial = 18, 1, 2
    features, targets = session_trials(root / "data/hyser/2.0.0", subject, session)
    test = trial - 1
    train = [i for i in range(len(targets)) if i != test]
    pca = pca_from_training([features[i] for i in train])
    observed = np.concatenate([targets[i] for i in train])

    design = np.concatenate([design_matrix(features[i], *pca) for i in train])
    weights, _, _, _ = linalg.lstsq(design, observed, cond=0.05, lapack_driver="gelsd")
    fir = design_matrix(features[test], *pca) @ weights

    records = dict(enumerate(zip(features, targets, strict=True)))
    projected = project(records, pca)
    train_pairs = [(histories(projected[i][0]), targets[i]) for i in train]
    mean, sd = observed.mean(axis=0), observed.std(axis=0, ddof=1)
    sd[sd == 0] = 1
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _ = fit_sequence("transformer", train_pairs, None, mean, sd, 17, device)
    transformer = predict_force(model, mean, sd, histories(projected[test][0]))

    ends = (TRIM + HISTORY + np.arange(len(targets[test]))) * WINDOW
    save_npz(root / "results/within_subject_replay.npz", subject=subject, session=session, trial=trial,
             time_s=ends / EMG_HZ, measured=targets[test], fir=fir, transformer=transformer)


if __name__ == "__main__":
    main()
