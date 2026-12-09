# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.7", "numpy==2.3.5"]
# ///
"""Plot held-out forces and compute paired, participant-level calibration effects."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from result_io import save_csv


def participant_means(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["protocol"] == "grouped":
            key = int(r["session"]), int(r["channels"]), r["method"], int(r["calibration_s"])
            groups[key][int(r["subject"])].append(float(r["rmse_pct_mvc"]))
    means = {}
    for key, people in groups.items():
        if sorted(people) != list(range(1, 21)) or any(len(values) != 20 for values in people.values()):
            raise ValueError(f"Incomplete four-trial, five-finger comparison for {key}")
        means[key] = np.array([np.mean(people[s]) for s in sorted(people)])
    return means


def paired_effects(means):
    draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
    for day in (1, 2):
        pairs = []
        for n in (16, 256):
            pairs.extend([((n, "population", 0), (n, "fresh", seconds)) for seconds in (5, 25)])
            pairs.append(((n, "prefix_mean", 25), (n, "fresh", 25)))
            pairs.append(((n, "time_shift", 25), (n, "fresh", 25)))
            if day == 2:
                pairs.append(((n, "carry", 25), (n, "fresh", 25)))
        pairs.append(((256, "fresh", 25), (16, "fresh", 25)))
        for reference, candidate in pairs:
            before, after = means[day, *reference], means[day, *candidate]
            delta = after - before
            lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
            yield dict(session=day, reference_channels=reference[0], reference=reference[1],
                       reference_seconds=reference[2], candidate_channels=candidate[0], candidate=candidate[1],
                       candidate_seconds=candidate[2], participants=len(delta), improved=int((delta < 0).sum()),
                       reference_rmse_pct_mvc=before.mean(), candidate_rmse_pct_mvc=after.mean(),
                       delta_points=delta.mean(), ci95_low=lo, ci95_high=hi)


def figure(path, trace, means):
    fig = plt.figure(figsize=(11.2, 6.4), layout="constrained")
    grid = fig.add_gridspec(6, 2, width_ratios=[1.55, 1], height_ratios=[.35, 1, 1, 1, 1, 1])
    headers = [fig.add_subplot(grid[0, i]) for i in range(2)]
    for ax, title in zip(headers, ("One unseen participant, five fingers", "Effect of calibration by participant")):
        ax.axis("off")
        ax.text(0, .85, title, va="center", fontsize=13, weight="semibold", transform=ax.transAxes)
    lines = [("measured", "Measured", "#263334", "-"), ("population", "Before", "#bb713a", "--"),
             ("calibrated", "After 25 s", "#007c80", "-")]
    for i, finger in enumerate(("thumb", "index", "middle", "ring", "little")):
        ax = fig.add_subplot(grid[i + 1, 0])
        rows = [r for r in trace if r["finger"] == finger]
        time = [float(r["time_s"]) for r in rows]
        for key, label, color, style in lines:
            ax.plot(time, [float(r[f"{key}_pct_mvc"]) for r in rows], style, color=color,
                    label=label, lw=1.25 if key == "measured" else 1, alpha=.93)
        ax.set_xlim(time[0], time[-1])
        ax.set_ylabel(finger.title(), fontsize=9)
        ax.grid(axis="y", color="#dce3e1", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        if i == 0:
            headers[0].legend(*ax.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0, -.5),
                              frameon=False, ncol=3, fontsize=9, borderaxespad=0)
        if i == 4:
            ax.set_xlabel("Time in trial (s)   ·   Force in %MVC", fontsize=10)
        else:
            ax.tick_params(axis="x", bottom=False, labelbottom=False)

    ax = fig.add_subplot(grid[1:, 1])
    people = np.arange(1, 21)
    for day, marker, color, offset in ((1, "o", "#0a7279", -.13), (2, "s", "#9c593a", .13)):
        change = means[day, 16, "fresh", 25] - means[day, 16, "population", 0]
        ax.scatter(change, people + offset, marker=marker, s=21, color=color, label=f"Day {day}", zorder=3)
    ax.axvline(0, color="#3f4c4a", lw=1)
    ax.set(yticks=people, yticklabels=[f"{s:02d}" for s in people], ylim=(20.6, .4),
           xlabel="After 25 s minus before (%MVC RMSE points)", ylabel="Held-out participant")
    ax.grid(axis="y", color="#e4e9e7", lw=.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    headers[1].legend(*ax.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0, -.5),
                      frameon=False, ncol=2, fontsize=9, borderaxespad=0)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/wearable"))
    root = parser.parse_args().results
    with (root / "scores.csv").open() as stream:
        means = participant_means(csv.DictReader(stream))
    with (root / "example.csv").open() as stream:
        trace = list(csv.DictReader(stream))
    save_csv(root / "paired_effects.csv", list(paired_effects(means)))
    figure(root / "calibration.png", trace, means)


if __name__ == "__main__":
    main()
