# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Evaluate full-pretrained, personally fine-tuned Transformer plus directional ridge on 200 trials."""

import csv
from pathlib import Path
from itertools import product

import numpy as np

from evaluate_finger_hybrid import DATA
from reproduce_random import FINGERS, TRIM, metrics, session_trials
from result_io import save_csv, save_npz
from wearable_decoder import DENSE_ELECTRODES
from within_subject_mixers import directional_fits, rms_bands


OUT = Path("results/directional_transfer")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open("results/within_subject_mixers.csv") as f:
        reference = {(int(r["subject"]), int(r["session"]), int(r["test_trial"]), r["finger"], r["model"]): r
                     for r in csv.DictReader(f) if r["model"] in ("directional", "transformer_blend")}
    with (np.load("results/within_subject_hybrid/expert_predictions.npz") as old,
          np.load("results/within_person_transfer/full_predictions.npz") as new):
        keys, actual, original = old["keys"], old["measured"], old["transformer"]
        np.testing.assert_array_equal(keys, list(product(range(1, 21), (1, 2), range(1, 6))))
        np.testing.assert_array_equal(keys, new["keys"])
        np.testing.assert_array_equal(old["fingers"], FINGERS)
        assert int(old["seed"]) == int(new["seed"]) == 17
        neural = new["pretrain_finetune_full"]
    rows, linear = [], []
    for subject in range(1, 21):
        for day in (1, 2):
            x, y = session_trials(DATA, subject, day, electrodes=DENSE_ELECTRODES)
            bands = [rms_bands(a, TRIM) for a in x]
            idx = np.flatnonzero((keys[:, 0] == subject) & (keys[:, 1] == day))
            np.testing.assert_array_equal(keys[idx, 2], np.arange(1, 6))
            for i, k in enumerate(idx):
                key = tuple(keys[k])
                np.testing.assert_array_equal(actual[k], y[i].astype(np.float32))
                alpha = float(reference[*key, "thumb", "directional"]["ridge_alpha"])
                model, = directional_fits(bands, y, [j for j in range(5) if j != i], [alpha])
                ridge = model.predict(bands[i])
                linear.append(ridge.astype(np.float32))
                for name, prediction in (("directional", ridge), ("transformer_blend", (ridge+original[k])/2),
                                         ("transfer_transformer", neural[k]), ("transfer_blend", (ridge+neural[k])/2)):
                    rmse, mae, r2 = metrics(prediction, y[i])
                    for j, finger in enumerate(FINGERS):
                        if name in ("directional", "transformer_blend"):
                            np.testing.assert_allclose(rmse[j], float(reference[*key, finger, name]["rmse_pct_mvc"]),
                                                       atol=2e-6, rtol=0)
                        rows.append(dict(subject=subject, session=day, test_trial=i+1, model=name, finger=finger,
                                         n_windows=len(ridge), rmse_pct_mvc=rmse[j], mae_pct_mvc=mae[j], r2=r2[j]))
        print(f"Verified and scored subject {subject:02d}", flush=True)
    save_csv(OUT / "within_scores.csv", rows)
    save_npz(OUT / "within_ridge.npz", keys=keys, ridge=np.asarray(linear), fingers=FINGERS)


if __name__ == "__main__":
    main()
