# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.7", "numpy==2.3.5"]
# ///
"""Plot the matched wearable comparisons and the individual returning-wearer results."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    directory = Path(__file__).resolve().parents[1] / "results/calibration_hybrid"
    with (directory / "paired.csv").open() as stream:
        rows = {(int(r["session"]), int(r["calibration_s"]), r["candidate"]): r for r in csv.DictReader(stream)
                if r["reference"] == "directional" and r["finger"] == "all" and r["reference_s"] == r["calibration_s"]}
    transfer = defaultdict(list)
    with (directory / "transfer_scores.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["method"] == "frozen" or r["calibration_s"] == "25":
                transfer[int(r["subject"]), r["method"]].append(float(r["rmse_pct_mvc"]))

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    groups = [(1, 5), (1, 25), (2, 5), (2, 25)]
    left.axhline(0, color=".4", linewidth=1.)
    for name, label, shift, color in (("equal", "50/50 branch blend", -.09, "#596e9c"),
                                      ("update_finger", "Per-finger update size", .09, "#077c73")):
        records = [rows[day, seconds, name] for day, seconds in groups]
        mean, lower, upper = (np.array([float(r[key]) for r in records]) for key in
                              ("delta_points", "ci95_low", "ci95_high"))
        left.errorbar(np.arange(len(groups)) + shift, mean, yerr=[mean - lower, upper - mean],
                      fmt="o", color=color, capsize=4, label=label)
    left.set(title="New wearers · 16 electrodes", ylabel="RMSE change vs directional ridge (%MVC points)",
             xticks=range(4), xticklabels=[f"Day {d}\n{s} seconds" for d, s in groups], xlim=(-.45, 3.45))
    left.legend(frameon=False, fontsize=9, loc="lower right")
    methods = ("frozen", "affine", "branch_affine")
    people = sorted({s for s, _ in transfer})
    means = np.array([[np.mean(transfer[s, m]) for m in methods] for s in people])
    for s, values in zip(people, means, strict=True):
        right.plot(range(3), values, "o-", color="#b05c36" if s == 15 else "#a2b2bf",
                   linewidth=1.5, markersize=4, label="Wearer 15" if s == 15 else None)
    right.plot(range(3), means.mean(axis=0), "D-", color="#16495c", linewidth=2.5, label="Six-wearer mean")
    right.set(title="Returning wearers · 256 electrodes", ylabel="Day-two RMSE (%MVC)", xticks=range(3),
              xticklabels=["Frozen\nday-one model", "25 s\ncombined gain", "25 s\nbranch gains"], xlim=(-.2, 2.2))
    right.legend(frameon=False, fontsize=9)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=".87", linewidth=.6)
        ax.set_axisbelow(True)
    fig.savefig(directory / "calibration_results.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
