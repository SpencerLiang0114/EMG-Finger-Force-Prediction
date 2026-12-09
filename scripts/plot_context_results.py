# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.7", "numpy==2.3.5"]
# ///
"""Plot validation context selection and held-out calibration from the saved scores."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(name):
    with (Path("results") / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    choices = read("context_selection.csv")
    test = [r for r in read("context_calibration.csv") if r["split"] == "test" and r["available"] == "True"]
    fir = [r for r in read("cross_user_fir.csv") if r["split"] == "test"]
    budgets = ("0", "1", "5", "10", "25")
    models = ("mamba", "transformer")
    colors = ("#176386", "#b6571c")
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), layout="constrained")
    ax = axes[0]
    contexts = (21, 50, 100)
    for model, color, marker in zip(models, ("#70518c", "#197762"), ("o", "s"), strict=True):
        groups = [[float(r["validation_rmse_v"]) * 1000 for r in choices
                   if r["model"] == model and int(r["context"]) == c] for c in contexts]
        means = np.mean(groups, axis=1)
        ax.plot(contexts, means, color=color, marker=marker, label=model.title(), zorder=3)
        ax.fill_between(contexts, np.min(groups, axis=1), np.max(groups, axis=1), color=color, alpha=.13)
    ax.set(title="Zero-shot validation", xlabel="EMG windows", ylabel="RMSE (mV)", xticks=contexts)
    ax.legend(frameon=False, fontsize=9)

    ticks = np.array([int(s) for s in budgets])
    fir_curve = [np.mean([float(r["rmse_pct_mvc"]) for r in fir if r["calibration_s"] == s]) for s in budgets]
    for ax, model in zip(axes[1:], models, strict=True):
        context = next(r["context"] for r in choices if r["model"] == model and r["selected_context"] == "True")
        group = [r for r in test if r["model"] == model and r["context"] == context]
        for method, color, marker in zip(("affine", "head"), colors, ("o", "s"), strict=True):
            curve = []
            for s in budgets:
                scores = [float(r["rmse_pct_mvc"]) for r in group if r["calibration_s"] == s
                          and r["calibration"] == ("zero" if s == "0" else method)]
                curve.append(np.mean(scores) if scores else np.nan)
            ax.plot(ticks, curve, color=color, marker=marker, label=method.title())
        ax.plot(ticks, fir_curve, color="#636970", linestyle="--", label="FIR affine")
        ax.set(title=f"{model.title()} · {context} windows", xlabel="Labeled seconds", xticks=ticks,
               xticklabels=budgets, ylabel="Test RMSE (%MVC)")
    axes[2].sharey(axes[1])
    axes[2].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("results/context_calibration.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
