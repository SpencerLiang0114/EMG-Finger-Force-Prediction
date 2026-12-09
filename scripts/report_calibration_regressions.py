# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.7", "numpy==2.3.5"]
# ///
"""Plot the 25-second change in held-out RMSE for every wearer and finger."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/wearable_faults"))
    directory = parser.parse_args().results
    with (directory / "regressions.csv").open() as stream:
        delta = {(int(r["session"]), int(r["subject"]), r["finger"]): float(r["delta_points"])
                 for r in csv.DictReader(stream) if r["calibration_s"] == "25"}
    fingers = ("thumb", "index", "middle", "ring", "little")
    fig, axes = plt.subplots(1, 2, figsize=(9, 8.7), sharey=True, layout="constrained")
    for day, ax in enumerate(axes, 1):
        values = np.array([[delta[day, p, finger] for finger in fingers] for p in range(1, 21)])
        im = ax.imshow(values, cmap="PuOr_r", vmin=-10, vmax=10, aspect="auto")
        ax.set(title=f"Day {day}", xticks=range(5), xticklabels=[f.title() for f in fingers],
               yticks=range(20), yticklabels=[f"{p:02d}" for p in range(1, 21)])
        ax.tick_params(top=False, labeltop=True, bottom=False, labelbottom=False, length=0, pad=5)
        for (i, j), v in np.ndenumerate(values):
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8,
                    color="white" if v <= -5.8 or v >= 7 else "#1c1c1c")
    axes[0].set_ylabel("Participant")
    fig.suptitle("Change in force error after 25 seconds of calibration", fontsize=15)
    fig.colorbar(im, ax=axes, location="bottom", fraction=0.04, pad=0.02, extend="both",
                 label="Calibrated RMSE minus population RMSE (MVC points)")
    fig.savefig(directory / "regressions.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
