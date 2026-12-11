# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "matplotlib==3.10.7"]
# ///
"""Compare Transformer training schedules with both the fixed FIR and directional ridge branches."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from finger_hybrid import predict_hybrid
from reproduce_random import FINGERS, metrics
from result_io import save_csv


BASE = Path("results/within_subject_hybrid")
OUTPUT = Path("results/within_person_transfer")
NAMES = ("personal", "pooled", "balanced_mix", "pretrain_finetune", "pooled_full", "pretrain_finetune_full")


def trial_scores(predicted, measured):
    if predicted.shape != (200, 1060, 5) or not np.isfinite(predicted).all():
        raise ValueError("Expected finite predictions on each benchmark timestamp and finger")
    return np.asarray([metrics(p, y) for p, y in zip(predicted, measured, strict=True)])


def load_scores(base, output):
    expected = np.array([(s, d, t) for s in range(1, 21) for d in (1, 2) for t in range(1, 6)])
    with (np.load(base / "expert_predictions.npz") as archive,
          np.load(base / "gates.npz") as gates, np.load(output / "predictions.npz") as transfer,
          np.load(output / "full_predictions.npz") as full,
          np.load(Path("results/directional_transfer/within_ridge.npz")) as ridge_archive):
        for a in (archive, transfer, full):
            np.testing.assert_array_equal(a["keys"], expected)
            assert int(a["seed"]) == 17
        np.testing.assert_array_equal(archive["fingers"], FINGERS)
        np.testing.assert_array_equal(ridge_archive["keys"], expected)
        np.testing.assert_array_equal(ridge_archive["fingers"], FINGERS)
        ridge = ridge_archive["ridge"].astype(np.float64)
        np.testing.assert_array_equal(gates["held_out_subjects"], np.arange(1, 21))
        fir, measured = (archive[k].astype(np.float64) for k in ("fir", "measured"))
        scores = {}
        for name in NAMES:
            if name == "personal":
                neural = archive["transformer"]
            else:
                neural = full[name] if name.endswith("_full") else transfer[name]
            neural = neural.astype(np.float64)
            hybrid = np.empty_like(neural)
            for s, table in zip(gates["held_out_subjects"], gates["held_out_tables"], strict=True):
                mask = expected[:, 0] == s
                hybrid[mask] = predict_hybrid(fir[mask], neural[mask], table)
            for model, pred in (("transformer", neural), ("hybrid", hybrid),
                                ("directional_blend", (neural + ridge) / 2)):
                scores[name, model] = trial_scores(pred, measured)

    # Cross-check every baseline trial/finger against the original published score file.
    with (base / "scores.csv").open() as stream:
        reference = list(csv.DictReader(stream))
    lookup = {tuple(k): i for i, k in enumerate(expected)}
    for model, original in (("transformer", "transformer"), ("hybrid", "adaptive_hybrid")):
        rows = [r for r in reference if r["model"] == original]
        assert len(rows) == 1000
        for r in rows:
            key = tuple(int(r[k]) for k in ("subject", "session", "test_trial"))
            got = scores["personal", model][lookup[key], :, FINGERS.index(r["finger"])]
            np.testing.assert_allclose(got, [float(r[k]) for k in ("rmse_pct_mvc", "mae_pct_mvc", "r2")],
                                       atol=1e-9, rtol=1e-9)
    return expected, scores


def summarize(keys, scores, out):
    trials, means, paired = [], [], []
    by_person = {}
    for (strategy, model), values in scores.items():
        for key, trial in zip(keys, values, strict=True):
            for f, finger in enumerate(FINGERS):
                trials.append(dict(strategy=strategy, model=model, subject=key[0], session=key[1],
                                   test_trial=key[2], finger=finger, n_windows=1060, rmse_pct_mvc=trial[0, f],
                                   mae_pct_mvc=trial[1, f], r2=trial[2, f]))
        for finger, x in [("all", values.mean(axis=2)), *zip(FINGERS, values.transpose(2, 0, 1), strict=True)]:
            rmse, mae, r2 = x.mean(axis=0)
            means.append(dict(strategy=strategy, model=model, finger=finger, rmse_pct_mvc=rmse,
                              mae_pct_mvc=mae, r2=r2))
        by_person[strategy, model] = values[:, 0].reshape(20, 10, 5).mean(axis=(1, 2))

    draws = np.random.default_rng(17).integers(20, size=(20000, 20))
    for a, b in combinations(scores, 2):
        delta = by_person[b] - by_person[a]
        low, high = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        paired.append(dict(reference_strategy=a[0], reference_model=a[1], strategy=b[0], model=b[1],
                           delta_rmse_points=delta.mean(), ci95_low=low, ci95_high=high,
                           participants_improved=int((delta < 0).sum()), participants=20))
    save_csv(out / "scores.csv", trials)
    save_csv(out / "summary.csv", means)
    save_csv(out / "comparison.csv", [row for row in means if row["model"] != "hybrid"])
    save_csv(out / "paired.csv", paired)
    return by_person


def plot(by_person, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), sharey=True, layout="constrained")
    for ax, model, title in zip(axes, ("transformer", "directional_blend"),
                                ("Transformer", "Transformer + directional ridge"), strict=True):
        values = np.stack([by_person[k, model] for k in ("personal", "pooled_full", "pretrain_finetune_full")])
        ax.plot(values, color="#9ba8b2", alpha=0.48, lw=0.8)
        ax.plot(values.mean(axis=1), "o-", color="#184c76", lw=2, label="Mean across 20 participants")
        ax.set_xticks(range(3), ("Personal only", "Pooled\n(full coverage)", "Pretrain + fine-tune\n(full coverage)"))
        ax.set_title(title)
        ax.grid(axis="y", color="#dde3e8", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean held-out RMSE (% MVC)")
    axes[-1].legend(loc="upper right", fontsize=8, frameon=False)
    fig.savefig(out / "participants.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    keys, scores = load_scores(BASE, args.output)
    people = summarize(keys, scores, args.output)
    plot(people, args.output)
    for (name, model), values in people.items():
        print(f"{name:18} {model:12} {values.mean():.4f}")


if __name__ == "__main__":
    main()
