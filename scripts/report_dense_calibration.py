# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "pandas==2.3.3", "matplotlib==3.10.7"]
# ///
"""Summarize paired calibration outcomes and render the featured measured recording."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from result_io import save_csv

OUT = Path("results/directional_transfer")
METHODS = ("frozen", "affine", "branch_affine", "readouts", "grid", "rotated", "selected")
UNITS = ["rmse_pct_mvc", "mae_pct_mvc", "r2_pct_mvc"]


def paired(reference, candidate, draws):
    assert reference.index.equals(candidate.index) and len(reference) == 20
    delta = (candidate - reference).to_numpy()
    low, high = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
    return dict(delta_points=delta.mean(), ci_low=low, ci_high=high, improved=int((delta < 0).sum()), people=len(delta))


def main():
    raw = pd.read_csv(OUT / "calibration_scores.csv")
    cols = ["protocol", "session", "subject", "test_trial", "finger", "calibration_s", "method"]
    assert not raw.duplicated(cols).any() and (raw.n_windows == 1060).all()
    assert len(raw) == 3*20*4*5*11
    picked = raw.query("selected == 1 and calibration_s > 0").assign(method="selected")
    d = pd.concat([raw, picked], ignore_index=True)
    summary = d.groupby(["protocol","session","calibration_s","method"])[UNITS].mean().reset_index()
    save_csv(OUT / "summary.csv", summary.to_dict("records"))
    draws = np.random.default_rng(17).integers(20, size=(20000,20))
    pairs = []
    for (protocol,day), subset in d.groupby(["protocol","session"]):
        by_subject = subset.groupby(["subject","calibration_s","method"]).rmse_pct_mvc.mean().unstack([1,2])
        for sec in (5,25):
            for method in METHODS[1:]:
                for ref_sec, ref in ((0,"frozen"), (sec,"readouts")):
                    if ref == method:
                        continue
                    pairs.append(dict(protocol=protocol,session=day,calibration_s=sec,method=method,
                                      reference_seconds=ref_sec,reference=ref,
                                      **paired(by_subject[ref_sec,ref], by_subject[sec,method],draws)))
    save_csv(OUT / "paired.csv", pairs)
    # Compare starting models on identical day-two recordings and calibration budgets.
    day_two = d[d.session == 2].groupby(["subject", "protocol", "calibration_s", "method"]).rmse_pct_mvc.mean()
    history = []
    for seconds, method in ((0, "frozen"), (5, "selected"), (25, "selected"), (5, "readouts"), (25, "readouts")):
        starts = day_two.xs((seconds, method), level=("calibration_s", "method")).unstack("protocol")
        history.append(dict(calibration_s=seconds, method=method, population_rmse=starts.first_time.mean(),
                            returning_rmse=starts.returning.mean(), **paired(starts.first_time, starts.returning, draws)))
    save_csv(OUT / "day_two_history.csv", history)
    within = pd.read_csv(OUT / "within_scores.csv").groupby(["subject","model"]).rmse_pct_mvc.mean().unstack()
    comp = [dict(reference=m, candidate="transfer_blend", mean_reference=within[m].mean(),
                 mean_candidate=within.transfer_blend.mean(), **paired(within[m],within.transfer_blend,draws))
            for m in within if m!="transfer_blend"]
    save_csv(OUT / "within_paired.csv",comp)

    with np.load("results/within_subject_replay.npz") as r:
        fingers = ("thumb","index","middle","ring","little")
        f = fingers.index(str(r["finger"]))
        ridge = r["extension"][:, f] - r["flexion"][:, f]
        neural = r["transformer"][:, f]
        fig,ax=plt.subplots(figsize=(9,3.1),layout="constrained")
        for label,curve,color in (("Measured",r["measured"][:,f],"#192a42"),("Directional ridge",ridge,"#b05b24"),
                                  ("Fine-tuned Transformer",neural,"#8466a5"),("Equal blend",(ridge+neural)/2,"#007b78")):
            ax.plot(r["time_s"],curve,label=label,color=color,lw=1.7 if label in ("Measured","Equal blend") else .9)
        ax.set(xlabel="Recording time (s)",ylabel="Force (% MVC)",
               title=f"Participant {int(r['subject'])}, day {int(r['session'])}, trial {int(r['trial'])} · {fingers[f]} finger")
        ax.legend(ncol=2,fontsize=8,frameon=False)
        ax.spines[["top","right"]].set_visible(False)
        fig.savefig("results/within_subject_blend_replay.png",dpi=180)
        plt.close(fig)


if __name__=="__main__":
    main()
