# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.7", "numpy==2.3.5", "pandas==2.3.3"]
# ///
"""Aggregate matched wearer scores across two training seeds and plot paired 25 s effects."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report_architectures import paired_vs


NAMES = {"multiscale_conv": "Multiscale convolution", "mamba2": "Mamba-2",
         "ssd": "Compact selective SSD", "rotating_ssm": "Rotating trapezoidal SSM"}
CONDITION = ["session", "calibration_s", "calibration_day"]
METRICS = ["rmse_pct_mvc", "mae_pct_mvc", "rmse_v"]


def main(directory):
    rows = pd.concat([pd.read_csv(directory / f"scores_{s}.csv") for s in (17, 29)])
    models = ["directional", "transformer", *NAMES, *(m + "_blend" for m in ("transformer", *NAMES))]
    conditions = [(d, s, d if s else 0) for d in (1, 2) for s in (0, 5, 25)] + [(2, 25, 1)]
    index = [*CONDITION, "subject", "test_trial", "finger"]
    expected = {(s, t, f) for s in range(1, 21) for t in range(2, 6)
                for f in ("thumb", "index", "middle", "ring", "little")}
    for condition, group in rows.groupby(CONDITION):
        cells = group.pivot(index=index[3:], columns=["model", "seed"], values="rmse_pct_mvc")
        if (set(cells.index) != expected or set(cells.columns) != {(m, s) for m in models for s in (17, 29)}
                or not np.isfinite(cells.to_numpy()).all()):
            raise ValueError(f"Incomplete paired cells for {condition}")
    if (set(rows.groupby(CONDITION).groups) != set(conditions) or not rows.n_windows.eq(1060).all()
            or not np.isfinite(rows[METRICS].to_numpy()).all()):
        raise ValueError("Unexpected scoring conditions, window counts or metrics")

    # Average the two independently scored fits before treating the wearer as the sampling unit.
    avg = rows.groupby([*index, "model"])[METRICS].mean().reset_index()
    means = avg.groupby([*CONDITION, "model"])[METRICS].mean()
    by_seed = rows.groupby([*CONDITION, "model", "seed"]).rmse_pct_mvc.mean().unstack().add_prefix("rmse_seed")
    means.join(by_seed).to_csv(directory / "summary.csv")
    draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
    comparisons = []
    for condition, group in avg.groupby(CONDITION):
        people = group.groupby(["subject", "model"]).rmse_pct_mvc.mean().unstack()
        for reference in ("directional", "transformer", "transformer_blend", "ssd", "ssd_blend"):
            effect = paired_vs(people, reference, draws).drop(index=reference).reset_index()
            comparisons.append(effect.assign(**dict(zip(CONDITION, condition, strict=True)), reference=reference))
    effects = pd.concat(comparisons)
    effects.to_csv(directory / "paired.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, sharex=True, layout="constrained")
    for day, ax in enumerate(axes, 1):
        subset = effects.query("session == @day and calibration_day == @day and calibration_s == 25")
        ax.axvline(0, color="0.6", linestyle="--", linewidth=1)
        for j, (reference, suffix, label, color) in enumerate((
                ("transformer", "", "Neural model alone", "#286381"),
                ("transformer_blend", "_blend", "50/50 with ridge", "#b25131"))):
            model = subset.loc[subset.reference == reference].set_index("model").loc[[m + suffix for m in NAMES]]
            diff = model.difference
            ax.errorbar(diff, np.arange(len(model)) + (j - .5) * .26,
                        xerr=np.stack((diff - model.ci_low, model.ci_high - diff)),
                        fmt="o", markersize=5, capsize=3, color=color, label=label)
        ax.set_title(f"Day {day}")
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.set_yticks(range(len(NAMES)), list(NAMES.values()))
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    fig.supxlabel("RMSE difference vs. matched Transformer (%MVC points, lower is better)", fontsize=10)
    fig.savefig(directory / "paired.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/temporal_mixers"))
    main(parser.parse_args().output)
