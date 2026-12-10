# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.7", "numpy==2.3.5", "pandas==2.3.3"]
# ///
"""Compare the fixed-history architectures on matched HySER trial–finger scores."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parents[1] / "results"
TRIAL = ["subject", "session", "test_trial", "finger"]
NEW = {"rnn": "RNN", "lstm": "LSTM", "cnn": "CNN", "cnn_lstm": "CNN–LSTM"}


def matched_rmse(rows, keys, models, window_column, expected_cells):
    scores = rows.pivot(index=keys, columns=models, values="rmse_pct_mvc")
    if (len(scores) != expected_cells or not rows[window_column].eq(1060).all()
            or not np.isfinite(scores.to_numpy()).all()):
        raise ValueError("Expected complete, matched trial–finger scores at 1,060 timestamps")
    return scores


def paired_vs(people, reference, draws):
    delta = people.sub(people[reference], axis="index")
    low, high = np.percentile(delta.to_numpy()[draws].mean(axis=1), [2.5, 97.5], axis=0)
    return pd.DataFrame({"difference": delta.mean(), "ci_low": low, "ci_high": high,
                         "people_better": (delta < 0).sum()}, index=delta.columns)


def within_subject():
    rows = pd.concat([
        pd.read_csv(RESULTS / "random_fir_folds.csv").assign(model="fir"),
        pd.read_csv(RESULTS / "within_subject_ridge.csv"),
        pd.read_csv(RESULTS / "within_subject_models.csv"),
        pd.read_csv(RESULTS / "within_subject_hybrid/scores.csv").query("model == 'adaptive_hybrid'"),
        pd.read_csv(RESULTS / "within_subject_architectures.csv"),
    ], ignore_index=True)
    scores = matched_rmse(rows, TRIAL, "model", "n_windows", 1000)
    people = scores.groupby(level="subject").mean()
    draws = np.random.default_rng(17).integers(len(people), size=(20_000, len(people)))
    summary = rows.groupby("model")[["rmse_pct_mvc", "mae_pct_mvc", "r2"]].mean()
    vs_hybrid = paired_vs(people, "adaptive_hybrid", draws)
    print(summary.join(vs_hybrid.add_prefix("vs_hybrid_")).sort_values("rmse_pct_mvc").round(4).to_string())
    print(paired_vs(people, "cnn", draws).add_prefix("vs_cnn_").round(4).to_string())
    print(scores.groupby(level="finger").mean().T.round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    jitter = np.random.default_rng(17).uniform(-0.18, 0.18, len(people))
    ax.axvline(0, color="#555555", linewidth=1, linestyle="--")
    order = summary.loc[list(NEW)].sort_values("rmse_pct_mvc").index
    for y, name in enumerate(order):
        ax.scatter(people[name] - people["adaptive_hybrid"], y + jitter, color="#658399", alpha=.7, s=21,
                   label="Participant" if y == 0 else None)
        mean, lo, hi = vs_hybrid.loc[name, ["difference", "ci_low", "ci_high"]]
        ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="D", color="#8a294b",
                    capsize=4, label="Mean and paired 95% interval" if y == 0 else None)
    ax.set(yticks=range(len(order)), yticklabels=[NEW[name] for name in order],
           xlabel="Difference from FIR–Transformer hybrid (RMSE in %MVC points)")
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.20), ncols=2, frameon=False)
    fig.savefig(RESULTS / "within_subject_architectures.png", dpi=160)
    plt.close(fig)


def cross_user():
    rows = pd.concat([pd.read_csv(RESULTS / name) for name in
                      ("cross_user_models.csv", "cross_user_architectures.csv")], ignore_index=True)
    rows = rows.loc[rows["split"] == "test"].copy()
    rows["seed"] = rows["seed"].fillna(0).astype(int)  # Linear fits have no training seed.
    scores = matched_rmse(rows, [*TRIAL, "calibration_s"], ["model", "seed"], "test_windows", 300)
    by_seed = scores.groupby(level="calibration_s").mean().T
    means = by_seed.groupby(level="model").mean()
    means["25 s seed min"] = by_seed[25].groupby(level="model").min()
    means["25 s seed max"] = by_seed[25].groupby(level="model").max()
    print(means.sort_values(25).round(4).to_string())


if __name__ == "__main__":
    within_subject()
    cross_user()
