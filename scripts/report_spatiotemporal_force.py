# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.7", "numpy==2.3.5", "pandas==2.3.3"]
# ///
"""Paired changes in five-finger RMSE for the HySER spatial and temporal ablations."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report_architectures import paired_vs


FACTORS = ("pooled", "spatial", "temporal", "spatiotemporal", "mixed_layout", "selective_ssd", "spatial_selective_ssd")
METRICS = ["rmse_pct_mvc", "mae_pct_mvc"]
CELL = ["session", "calibration_s", "subject", "test_trial", "finger"]
REFERENCES = ("transformer", "transformer_blend", "mamba2", "mamba2_blend", "multiscale_conv", "multiscale_conv_blend")
CONTRASTS = [
    ("spatial", "pooled"), ("temporal", "pooled"), ("spatiotemporal", "pooled"),
    ("spatiotemporal", "temporal"), ("spatiotemporal", "spatial"), ("spatiotemporal", "mixed_layout"),
    ("spatial_selective_ssd", "selective_ssd"),
    ("spatiotemporal", "directional"), ("spatial_selective_ssd", "directional"),
    ("spatiotemporal", "transformer"), ("spatial_selective_ssd", "transformer"),
    ("spatiotemporal_blend", "transformer_blend"), ("spatial_selective_ssd_blend", "transformer_blend"),
]


def pool_results(directory, reference):
    rows = pd.concat([pd.read_csv(p) for p in sorted(directory.glob("*_scores.csv"))], ignore_index=True)
    rows["model"] += rows.readout.map({"neural": "", "equal_blend": "_blend"})
    expected = pd.MultiIndex.from_product([(1, 2), (0, 25), range(1, 21), range(2, 6),
                                           ("thumb", "index", "middle", "ring", "little")], names=CELL)
    variants = [m + suffix for m in FACTORS for suffix in ("", "_blend")]
    if (set(zip(rows.seed, rows.model, strict=True)) != {(s, m) for s in (17, 29) for m in variants}
            or not rows.pairs.eq(rows.calibration_s.map({0: 0, 25: 122})).all()):
        raise ValueError("Unexpected seed, model or calibration budget")
    controls = pd.concat([pd.read_csv(reference / f"scores_{s}.csv") for s in (17, 29)])
    # Retain the one deterministic ridge fit and both training seeds for all neural controls.
    keep = controls.model.isin(REFERENCES) | (controls.model.eq("directional") & controls.seed.eq(17))
    fresh = (controls.calibration_s == 25) & (controls.calibration_day == controls.session)
    controls = controls[keep & ((controls.calibration_s == 0) | fresh)]
    required = {(s, m) for s in (17, 29) for m in REFERENCES} | {(17, "directional")}
    if set(zip(controls.seed, controls.model, strict=True)) != required:
        raise ValueError("Missing temporal reference model or training seed")
    all_rows = pd.concat([rows, controls], ignore_index=True)
    if (all_rows.duplicated(["seed", "model", *CELL]).any() or not all_rows.n_windows.eq(1060).all()
            or not all_rows.fold.eq((all_rows.subject - 1) // 4 + 1).all()
            or not np.isfinite(all_rows[METRICS].to_numpy()).all()):
        raise ValueError("Invalid, duplicate or mismatched trial–finger observations")
    for _, group in all_rows.groupby(["seed", "model"]):
        if not group.set_index(CELL).index.sort_values().equals(expected.sort_values()):
            raise ValueError("Missing trial–finger observations")

    by_seed = all_rows.groupby(["session", "calibration_s", "model", "seed"]).rmse_pct_mvc.mean().unstack()
    avg = all_rows.groupby([*CELL, "model"])[METRICS].mean().reset_index()
    summary = avg.groupby(["session", "calibration_s", "model"])[METRICS].mean()
    summary.join(by_seed.add_prefix("rmse_seed")).to_csv(directory / "summary.csv")
    return avg


def report(directory, reference):
    avg = pool_results(directory, reference)
    draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
    contrasts = []
    for (day, budget), group in avg.groupby(["session", "calibration_s"]):
        people = group.groupby(["subject", "model"]).rmse_pct_mvc.mean().unstack()
        for candidate, base in CONTRASTS:
            result = paired_vs(people[[candidate, base]], base, draws).loc[candidate].to_dict()
            contrasts.append(dict(session=day, calibration_s=budget, model=candidate, reference=base, **result))
    effects = pd.DataFrame(contrasts)
    effects["people_better"] = effects.people_better.astype(int)
    effects.to_csv(directory / "paired.csv", index=False)

    comparisons = [
        ("spatiotemporal", "pooled", "Spatial + diagonal SSM vs pooled"),
        ("spatiotemporal", "temporal", "Add spatial block to diagonal SSM"),
        ("spatiotemporal", "mixed_layout", "Anatomical vs mixed electrode groups"),
        ("spatial_selective_ssd", "selective_ssd", "Add spatial block to selective SSD"),
        ("spatiotemporal_blend", "transformer_blend", "Diagonal SSM vs Transformer, both blended"),
        ("spatial_selective_ssd_blend", "transformer_blend", "Selective SSD vs Transformer, both blended"),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    fresh = effects[effects.calibration_s == 25].set_index(["session", "model", "reference"])
    for day, color in ((1, "#296386"), (2, "#a3512e")):
        for i, (candidate, base, _) in enumerate(comparisons):
            r = fresh.loc[(day, candidate, base)]
            ax.plot([r.ci_low, r.ci_high], [i + (day-1.5)*.23]*2, color=color)
            ax.plot(r.difference, i + (day-1.5)*.23, "o", color=color, markersize=4,
                    label=f"Day {day}" if i == 0 else None)
    ax.axvline(0, color="0.5", linewidth=1, linestyle="--")
    ax.set_yticks(range(len(comparisons)), [label for _, _, label in comparisons])
    ax.invert_yaxis()
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(ncols=2, loc="lower right", bbox_to_anchor=(1, 1), frameon=False)
    ax.set_xlabel("Paired RMSE difference (%MVC points), lower favors the first model")
    fig.savefig(directory / "paired.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/spatiotemporal_force"))
    parser.add_argument("--reference", type=Path, default=Path("results/temporal_mixers"))
    args = parser.parse_args()
    report(args.output, args.reference)
