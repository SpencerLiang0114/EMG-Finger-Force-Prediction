# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Export the scored 50/50 blend, both directional heads and the archived Transformer trace."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from force_signal import EMG_HZ, FINGERS, HISTORY, WINDOW
from reproduce_random import TRIM, metrics, session_trials
from result_io import save_npz
from wearable_decoder import DENSE_ELECTRODES
from within_subject_mixers import fit_directional, rms_bands


def main():
    root = Path(__file__).resolve().parents[1]
    results = root / "results"
    cells, wearer_errors = defaultdict(dict), defaultdict(list)
    with (results / "directional_transfer/within_scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            person = int(row["subject"])
            key = person, int(row["session"]), int(row["test_trial"]), row["finger"]
            error = float(row["rmse_pct_mvc"])
            cells[key][row["model"]] = error
            if row["model"] == "transfer_blend":
                wearer_errors[person].append(error)
    best = min(wearer_errors, key=lambda p: np.mean(wearer_errors[p]))
    _, selected = min((v["transfer_blend"], k) for k, v in cells.items()
                      if k[0] == best and v["transfer_blend"] < min(v["directional"], v["transfer_transformer"]))
    subject, session, trial, finger = selected
    x, y = session_trials(root / "data/hyser/2.0.0", subject, session, electrodes=DENSE_ELECTRODES)
    test = trial - 1
    train = [i for i in range(5) if i != test]
    _, ridge = fit_directional([rms_bands(x[i], TRIM) for i in train], [y[i] for i in train])
    flexion, extension = np.split(ridge.predict_heads(rms_bands(x[test], TRIM)), 2, axis=1)
    directional = extension - flexion
    with np.load(results / "within_subject_hybrid/expert_predictions.npz") as archive:
        index = list(map(tuple, archive["keys"])).index(selected[:3])
        np.testing.assert_array_equal(archive["measured"][index], y[test].astype(np.float32))
        np.testing.assert_array_equal(archive["fingers"], FINGERS)
        fir = archive["fir"][index]
    with np.load(results / "within_person_transfer/full_predictions.npz") as archive:
        np.testing.assert_array_equal(archive["keys"][index], selected[:3])
        transformer = archive["pretrain_finetune_full"][index]
    for model, pred in (("directional", directional), ("transfer_transformer", transformer),
                        ("transfer_blend", (directional + transformer) / 2)):
        expected = [cells[subject, session, trial, f][model] for f in FINGERS]
        np.testing.assert_allclose(metrics(pred, y[test])[0], expected, rtol=0, atol=1e-6)
    ends = (TRIM + HISTORY + np.arange(len(y[test]))) * WINDOW
    save_npz(results / "within_subject_replay.npz", subject=subject, session=session, trial=trial,
             finger=finger, time_s=ends / EMG_HZ, measured=y[test], flexion=flexion, extension=extension,
             transformer=transformer, fir=fir)


if __name__ == "__main__":
    main()
