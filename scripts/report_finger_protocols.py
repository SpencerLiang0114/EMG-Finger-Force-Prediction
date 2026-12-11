# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.7", "numpy==2.3.5"]
# ///
"""Plot paired changes from 25-second free-movement calibration for the two prediction tasks."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    directory = Path(__file__).resolve().parents[1] / "results/finger_protocols"
    with (directory / "protocol_paired.csv").open() as stream:
        scores = {(r["endpoint"], r["candidate"], r["session"]): r for r in csv.DictReader(stream)
                  if r["finger"] == "all" and r["reference"] == "random25"}
    labels = {"synchronous25": "Synchronous · 25 s",
              "mixed25": "Free + isolated · 25 s",
              "serial_all25": "Each finger · 5 sensors · 25 s",
              "serial_target25": "Each finger · 1 sensor · 25 s",
              "serial_all125": "Each finger · 5 sensors · 125 s",
              "serial_target125": "Each finger · 1 sensor · 125 s"}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), sharex=True, sharey=True, layout="constrained")
    positions = np.arange(len(labels))
    for ax, endpoint, title in zip(axes, ("random", "isolated_active"),
                                   ("Free multi-finger movement", "Cued finger in isolation"), strict=True):
        ax.axvline(0, color="#7d858a", lw=1)
        for day, offset, color, marker in (("1", -.13, "#215b8b", "o"), ("2", .13, "#b45618", "s")):
            rows = [scores[endpoint, name, day] for name in labels]
            delta, low, high = ([float(r[key]) for r in rows] for key in ("delta", "ci95_low", "ci95_high"))
            ax.errorbar(delta, positions + offset, xerr=[np.subtract(delta, low), np.subtract(high, delta)],
                        fmt=marker, color=color, ms=4, elinewidth=1.2, capsize=2.5, label=f"Day {day}")
        ax.set_title(title, fontsize=11, weight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=.15)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(positions, labels.values())
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.supxlabel("RMSE change vs 25 s of free movement (MVC points, lower is better)", fontsize=10)
    fig.savefig(directory / "calibration_protocols.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
