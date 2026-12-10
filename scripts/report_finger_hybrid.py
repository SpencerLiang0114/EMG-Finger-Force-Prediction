# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.7", "numpy==2.3.5"]
# ///
"""Plot participant-level changes in error and the FIR fractions of the frozen gate."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    directory = Path(__file__).resolve().parents[1] / "results/within_subject_hybrid"
    with np.load(directory / "gates.npz") as gates:
        fingers, people, table = gates["fingers"], gates["held_out_subjects"], gates["fixed_table"]
        knots = [f"{k:g}" for k in gates["knots"]]
        knots[-1] += "+"
    cells = defaultdict(list)
    with (directory / "scores.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            cells[row["model"], int(row["subject"]), row["finger"]].append(float(row["rmse_pct_mvc"]))
    with (directory / "paired.csv").open(newline="") as stream:
        intervals = {r["finger"]: r for r in csv.DictReader(stream)
                     if r["protocol"] == "leave_one_wearer_out" and r["reference"] == "transformer"}

    fig = plt.figure(figsize=(10.2, 6.0), layout="constrained")
    grid = fig.add_gridspec(3, 5, height_ratios=(2.5, .24, 1.8))
    ax = fig.add_subplot(grid[0, :])
    jitter = np.random.default_rng(17).uniform(-.15, .15, size=len(people))
    ax.axhline(0, color="#444444", linewidth=1)
    for i, finger in enumerate(fingers):
        delta = [np.mean(cells["adaptive_hybrid", p, finger]) - np.mean(cells["transformer", p, finger])
                 for p in people]
        ax.scatter(i + jitter, delta, color="#7896a5", alpha=.72, s=22, edgecolors="none",
                   label="Participant" if i == 0 else None)
        mean, low, high = (float(intervals[finger][k]) for k in ("delta_points", "ci95_low", "ci95_high"))
        ax.errorbar(i, mean, yerr=[[mean - low], [high - mean]], fmt="D", color="#862c46",
                    capsize=5, linewidth=2, label="Mean and paired 95% interval" if i == 0 else None)
    ax.set(title="Change in held-out error versus the Transformer", ylabel="Hybrid − Transformer\nRMSE (%MVC points)",
           xticks=range(5), xticklabels=[f.title() for f in fingers], xlim=(-.55, 4.55))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="best", ncols=2, fontsize=9)
    label = fig.add_subplot(grid[1, :])
    label.set_axis_off()
    label.text(.5, 0, "FIR share learned from participants 01–14", ha="center", fontsize=12)
    for f, finger in enumerate(fingers):
        ax = fig.add_subplot(grid[2, f])
        ax.imshow(table[f], origin="lower", vmin=0, vmax=1, cmap="Blues")
        for i, j in np.ndindex(table[f].shape):
            w = table[f, i, j]
            ax.text(j, i, f"{w:.0%}", ha="center", va="center", color="white" if w > .58 else "#142838",
                    fontsize=9)
        ax.set(title=finger.title(), xticks=range(3), xticklabels=knots, yticks=range(3), yticklabels=knots)
        ax.tick_params(length=0, labelsize=9)
        if f == 0:
            ax.set_ylabel("|FIR| (%MVC)")
        if f == 2:
            ax.set_xlabel("|Transformer| (%MVC)")
    fig.savefig(directory / "finger_hybrid.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
