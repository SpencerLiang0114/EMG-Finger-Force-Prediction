# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.7", "numpy==2.3.5"]
# ///
"""Plot the effect of force-reading rate and recording duration from the paired evaluation tables."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def figure(directory):
    with (directory / "paired.csv").open() as stream:
        rates = [r for r in csv.DictReader(stream) if r["calibration_s"] == "25"]
    with (directory / "schedule.csv").open() as stream:
        schedules = {r["session"]: r for r in csv.DictReader(stream)}
    counts = sorted({int(r["force_readings"]) for r in rates})
    margin = float(rates[0]["margin_points"])
    fig, (budget, duration) = plt.subplots(1, 2, figsize=(9.5, 4.0), layout="constrained",
                                           gridspec_kw={"width_ratios": [1.35, 1]})
    budget.set_xscale("log")
    for day, color, marker, offset in (("1", "#00746e", "o", -0.045), ("2", "#a05224", "s", 0.045)):
        rows = sorted((r for r in rates if r["session"] == day), key=lambda r: int(r["force_readings"]))
        effect = np.array([float(r["delta_points"]) for r in rows])
        low = np.array([float(r["ci95_low"]) for r in rows])
        high = np.array([float(r["ci95_high"]) for r in rows])
        budget.errorbar(np.asarray(counts) * np.exp(offset), effect, yerr=[effect - low, high - effect],
                        color=color, fmt=marker + "-", capsize=4, lw=1.6, label=f"Day {day}")
        schedule = schedules[day]
        values = [float(schedule[k]) for k in ("reference_rmse_pct_mvc", "candidate_rmse_pct_mvc")]
        duration.plot([0, 1], values, marker=marker, color=color, lw=1.8)
        for x, value in enumerate(values):
            duration.annotate(f"{value:.2f}", (x, value), xytext=(0, 8), textcoords="offset points",
                              ha="center", fontsize=9, color=color)
    budget.axhline(0, color="#626a6b", lw=0.9)
    budget.axhline(margin, color="#626a6b", lw=1, ls="--")
    budget.annotate(f"{margin:g}-point margin", xy=(0.97, margin), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", ha="right", fontsize=9, color="#40484a")
    budget.set(xticks=counts, xticklabels=counts, xlim=(counts[0] / 1.45, counts[-1] * 1.45),
               xlabel="Five-finger readings in 25 seconds", ylabel="Change from 100 Hz baseline (MVC points)")
    budget.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
    duration.set(xticks=[0, 1], xticklabels=["First 5 seconds", "Across 25 seconds"], xlim=(-0.23, 1.23),
                 ylabel="Mean RMSE (%MVC)")
    duration.margins(y=0.22)
    for ax, title in ((budget, "Accuracy cost of fewer readings"), (duration, "Where 125 readings fall")):
        ax.set_title(title, loc="left", fontweight="semibold", fontsize=12, pad=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e2e6e5", lw=0.7)
        ax.set_axisbelow(True)
    budget.legend(frameon=False, loc="upper right")
    fig.savefig(directory / "sampling.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/sparse_calibration"))
    figure(parser.parse_args().results)
