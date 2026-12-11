# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.7", "numpy==2.3.5", "scipy==1.15.3"]
# ///
"""Pair array attention and occlusion results by wearer, day, trial and finger."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from force_signal import FINGERS
from result_io import save_csv
from wearable_decoder import GRIDS


def paired_results(rows):
    cells = {}
    for r in rows:
        key = int(r["channels"]), int(r["session"]), r["method"]
        if key not in cells:
            cells[key] = np.full((20, 4, len(FINGERS)), np.nan)
        index = int(r["subject"]) - 1, int(r["test_trial"]) - 2, FINGERS.index(r["finger"])
        if np.isfinite(cells[key][index]):
            raise ValueError(f"Duplicate score for {key}, {index}")
        cells[key][index] = float(r["rmse_pct_mvc"])
    draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
    for (channels, day, method), values in cells.items():
        if method == "baseline":
            continue
        references = ["baseline"]
        if method == "dynamic_finger":
            references += ["static_finger", "dynamic_hand", "dynamic_mixed"]
        if method == "personal_finger":
            references += ["personal_hand", "dynamic_finger"]
        for reference in references:
            before = cells[channels, day, reference].mean(axis=1)
            after = values.mean(axis=1)
            delta = after - before
            if not np.isfinite(delta).all():
                raise ValueError(f"Missing paired score for {channels}, day {day}, {method}")
            for f, finger in enumerate((*FINGERS, "hand")):
                d = delta[:, f] if finger != "hand" else delta.mean(axis=1)
                ref = before[:, f] if finger != "hand" else before.mean(axis=1)
                low, high = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
                yield dict(channels=channels, session=day, finger=finger, reference=reference, candidate=method,
                           reference_rmse=ref.mean(), candidate_rmse=(ref + d).mean(), delta_points=d.mean(),
                           ci95_low=low, ci95_high=high, improved=int((d < 0).sum()), participants=len(d))


def plot(rows, path):
    lookup = {(r["channels"], r["session"], r["finger"], r["candidate"]): r for r in rows
              if r["reference"] == "baseline"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", width_ratios=[1.25, 1])
    ax, heat = axes
    ax.axvline(0, color="#7c8489", lw=1)
    for j, (channels, day) in enumerate([(16, 1), (16, 2), (256, 1), (256, 2)]):
        effects = [lookup[channels, day, finger, "dynamic_finger"] for finger in (*FINGERS, "hand")]
        mid = np.array([r["delta_points"] for r in effects])
        bounds = np.array([[r[k] for r in effects] for k in ("ci95_low", "ci95_high")])
        ax.errorbar(mid, np.arange(len(effects)) + (j - 1.5) * .16, xerr=abs(bounds - mid),
                    fmt="o" if day == 1 else "s", markersize=4, lw=1.3, capsize=2,
                    color="#08746c" if channels == 16 else "#82416e", mfc="white" if day == 1 else None,
                    label=f"{channels} ch · day {day}")
    ax.set(yticks=range(6), yticklabels=[f.title() for f in (*FINGERS, "hand")],
           xlabel="Attention − baseline RMSE (%MVC points)", title="Cross-wearer finger-specific attention")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, ncols=2, loc="upper center", bbox_to_anchor=(.5, -.13))
    ax.spines[["top", "right"]].set_visible(False)
    matrix = np.array([[lookup[256, 2, f, f"omit_{g}"]["delta_points"] for g in GRIDS] for f in FINGERS])
    limit = np.abs(matrix).max()
    heat.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for i, j in np.ndindex(matrix.shape):
        heat.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center",
                  color="white" if abs(matrix[i, j]) > .60 * limit else "#1c2731")
    heat.set(xticks=range(4), xticklabels=GRIDS, yticks=range(5), yticklabels=[f.title() for f in FINGERS],
             xlabel="Array set to its training mean", title="Occlusion cost · 256 channels, day 2")
    heat.tick_params(length=0)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/array_attention"))
    directory = parser.parse_args().results
    with (directory / "scores.csv").open(newline="") as stream:
        rows = list(paired_results(csv.DictReader(stream)))
    save_csv(directory / "paired.csv", rows)
    plot(rows, directory / "array_attention.png")


if __name__ == "__main__":
    main()
