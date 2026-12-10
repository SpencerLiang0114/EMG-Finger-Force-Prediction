# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Evaluate sequence models on the within-subject folds of HySER Table VII."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from compare_models import histories, project
from cross_user_fir import metrics
from reproduce_random import FINGERS, session_trials, trial_folds
from sequence_models import SEQUENCE_MODELS, fit_sequence, predict_force


MODELS = ("mamba", "transformer")
FIR_RESULTS = Path(__file__).resolve().parents[1] / "results" / "random_fir_folds.csv"


def score_session(root, subject, session, models, seed, device):
    features, targets = session_trials(root, subject, session)
    records = dict(enumerate(zip(features, targets, strict=True)))
    for test, train_ids, pca in trial_folds(features):
        projected = project(records, pca)
        pairs = {i: (histories(tokens), y) for i, (tokens, y) in projected.items()}
        train = [pairs[i] for i in train_ids]
        observed = np.concatenate([y for _, y in train])
        mean, sd = observed.mean(axis=0), observed.std(axis=0, ddof=1)
        sd[sd == 0] = 1
        x_test, actual = pairs[test]
        for name in models:
            model, epochs = fit_sequence(name, train, None, mean, sd, seed, device)
            predicted = predict_force(model, mean, sd, x_test)
            rmse, mae, r2 = metrics(predicted, actual)
            for i, finger in enumerate(FINGERS):
                yield dict(model=name, seed=seed, epochs=epochs, subject=subject, session=session,
                           test_trial=test + 1, finger=finger, n_windows=len(actual),
                           rmse_pct_mvc=rmse[i], mae_pct_mvc=mae[i], r2=r2[i])


def report_comparison(rows, fir_path=FIR_RESULTS):
    def key(row):
        return tuple(str(row[k]) for k in ("subject", "session", "test_trial", "finger"))

    with fir_path.open(newline="") as stream:
        baseline = {key(r): r for r in csv.DictReader(stream)}
    for name in dict.fromkeys(r["model"] for r in rows):
        group = [r for r in rows if r["model"] == name]
        subject_fingers = defaultdict(list)
        for row in group:
            reference = baseline[key(row)]
            if int(row["n_windows"]) != int(reference["n_windows"]):
                raise ValueError(f"Scored window counts differ from FIR for {key(row)}")
            subject_fingers[row["subject"], row["finger"]].append(
                (float(row["rmse_pct_mvc"]), float(reference["rmse_pct_mvc"]))
            )
        cells = np.stack([np.mean(errors, axis=0) for errors in subject_fingers.values()])
        rmse, fir = cells.mean(axis=0)
        spread = cells[:, 0].std(ddof=1)
        print(f"{name}: {rmse:.4f} ± {spread:.4f} %MVC over {len(group) // len(FINGERS)} trials, "
              f"paired FIR {fir:.4f}, difference {rmse - fir:+.4f} points")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--subjects", type=int, nargs="+", choices=range(1, 21), default=range(1, 21))
    parser.add_argument("--sessions", type=int, nargs="+", choices=(1, 2), default=(1, 2))
    parser.add_argument("--models", nargs="+", choices=SEQUENCE_MODELS, default=MODELS)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    models = list(dict.fromkeys(args.models))
    print(f"Within-subject training on {device}, seed {args.seed}.", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=args.output.parent) as staging:
        pending = Path(staging) / args.output.name
        with pending.open("w", newline="") as stream:
            writer = None
            for subject in sorted(set(args.subjects)):
                for session in sorted(set(args.sessions)):
                    scores = list(score_session(args.data, subject, session, models, args.seed, device))
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=scores[0].keys(), lineterminator="\n")
                        writer.writeheader()
                    writer.writerows(scores)
                    stream.flush()
                    rows.extend(scores)
                    print(f"Scored subject {subject:02d}, session {session}.", flush=True)
        report_comparison(rows)
        pending.replace(args.output)
    print(f"Saved {len(rows)} trial/finger scores to {args.output}.")


if __name__ == "__main__":
    main()
