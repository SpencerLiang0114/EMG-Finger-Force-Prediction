import csv
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from cross_user_fir import TEST, TRAIN, VALIDATION
from evaluate_directional_calibration import direction_penalties, paired_results
from evaluate_wearable import grouped_folds
from force_signal import FINGERS
from recording_io import read_measurements
from reproduce_random import percent_mvc
from sparse_calibration import CalibrationModel, match_windows
from wearable_decoder import ForceDecoder


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/directional_calibration"
LEGACY = ROOT / "results/sparse_calibration"
LABELS = LEGACY / "subject18_s1_t1_5hz.csv"


class DirectionalCalibrationTests(unittest.TestCase):
    def test_independent_direction_solves_and_rectification(self):
        rng = np.random.default_rng(16)
        electrodes = ("FP-3-3", "ED-3-3")
        masks = direction_penalties(electrodes, 4)
        np.testing.assert_array_equal(masks, [[1, 4, 1, 4, 1, 4, 1], [4, 1, 4, 1, 4, 1, 1]])
        base = ForceDecoder(electrodes, rng.normal(size=6), rng.uniform(.5, 2, 6),
                            rng.normal(size=(6, 10)), rng.normal(size=10), 10, directional=True)
        precision = np.repeat([np.diag(mask) for mask in masks], 5, axis=0)
        model = CalibrationModel(base, precision, 0.1)
        x, y = rng.normal(size=(32, 6)), rng.normal(size=(32, 5))
        session = model.start()
        session.add_pairs(x[:7], y[:7])
        session.add_pairs(x[7:], y[7:])
        fit = session.fit()

        design = np.column_stack(((x - base.mean) / base.scale, np.ones(len(x))))
        prior = np.vstack((base.weights, base.bias))
        expected = []
        for i, target in enumerate(np.hstack([np.maximum(-y, 0), np.maximum(y, 0)]).T):
            reg = np.diag(np.sqrt(len(x) * model.strength * masks[i // 5]))
            coefficient = np.linalg.lstsq(np.vstack((design, reg)), np.r_[target, reg @ prior[:, i]], rcond=None)[0]
            expected.append(coefficient)
        np.testing.assert_allclose(np.vstack((fit.weights, fit.bias)), np.array(expected).T)
        raw = design @ np.array(expected).T
        np.testing.assert_allclose(fit.predict(x), np.maximum(raw[:, 5:], 0) - np.maximum(raw[:, :5], 0))
        self.assertTrue(np.any(raw < 0))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profile.npz"
            fit.save(path)
            loaded = ForceDecoder.load(path)
            np.testing.assert_array_equal(loaded.predict(x), fit.predict(x))
            replace(fit, directional=False).save(path)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                ForceDecoder.load(path)

    def test_shipped_replay_matches_reference_curves_at_both_budgets(self):
        with np.load(RESULTS / "replay.npz", allow_pickle=False) as data:
            at, volts = read_measurements(LABELS)
            old = CalibrationModel.load(LEGACY / "calibrator.npz")
            new = CalibrationModel.load(RESULTS / "calibrator.npz")
            self.assertEqual(new.min_prior_pairs, 122)
            with (RESULTS / "scores.csv").open() as stream:
                rows = {(r["method"], int(r["calibration_s"]), r["finger"]): r for r in csv.DictReader(stream)
                        if (r["protocol"], r["subject"], r["session"], r["test_trial"]) == ("reference", "18", "1", "2")}
            profiles = [("directional_population", 0, new.base)]
            for seconds, count in ((5, 22), (25, 122)):
                keep = at < seconds * 2048
                x, y = match_windows(data["support_ends"], data["support_x"], at[keep], volts[keep])
                self.assertEqual(len(x), count)
                for method, model in (("legacy_sparse", old), ("anatomical", replace(new, min_prior_pairs=0)),
                                      ("prior_floor", new)):
                    session = model.start()
                    session.add_pairs(x, y)
                    profiles.append((method, seconds, session.fit()))
            self.assertEqual(len(data["time_s"]), 1060)
            for method, seconds, profile in profiles:
                prediction = percent_mvc(profile.predict(data["query_x"]), data["mvc_scales"])
                error = prediction - data["measured_pct_mvc"]
                for i, finger in enumerate(FINGERS):
                    row = rows[method, seconds, finger]
                    self.assertAlmostEqual(np.sqrt(np.mean(error[:, i]**2)), float(row["rmse_pct_mvc"]), places=10)
                    self.assertAlmostEqual(np.mean(np.abs(error[:, i])), float(row["mae_pct_mvc"]), places=10)

    def test_validation_minima_and_paired_baseline_parity(self):
        with (RESULTS / "selections.csv").open() as stream:
            grid = list(csv.DictReader(stream))
        for fold, split in enumerate([(TRAIN, VALIDATION, TEST), *grouped_folds()]):
            subset = [r for r in grid if int(r["fold"]) == fold]
            for name in ("signed_ridge", "signed_update", "two_heads", "anatomical"):
                group = [r for r in subset if r["method"] == name]
                selected, = [r for r in group if r["selected"] == "True"]
                self.assertEqual(selected, min(group, key=lambda r: float(r["validation_rmse_v"])))
                for field, ids in zip(("train", "validation", "test"), split, strict=True):
                    self.assertEqual(list(map(int, selected[field].split())), list(ids))

        keys = ("protocol", "fold", "subject", "session", "test_trial", "finger", "calibration_s")
        metrics = ("rmse_pct_mvc", "mae_pct_mvc", "r2_pct_mvc", "rmse_v", "mae_v", "r2_v")
        with (LEGACY / "scores.csv").open() as stream:
            original = {tuple(r[k] for k in keys): [float(r[m]) for m in metrics] for r in csv.DictReader(stream)
                        if r["method"] == "population" or (r["selected"], r["force_hz"]) == ("True", "5")}
        with (RESULTS / "scores.csv").open() as stream:
            scores = list(csv.DictReader(stream))
        for row in scores:
            if row["method"] in ("legacy_sparse", "legacy_population"):
                baseline = original.pop(tuple(row[k] for k in keys))
                np.testing.assert_allclose([float(row[m]) for m in metrics], baseline, rtol=1e-10, atol=1e-12)
            for key in ("session", "subject", "test_trial", "calibration_s"):
                row[key] = int(row[key])
            row["rmse_pct_mvc"] = float(row["rmse_pct_mvc"])
        self.assertFalse(original)
        with (RESULTS / "paired.csv").open() as stream:
            for actual, computed in zip(csv.DictReader(stream), paired_results(scores), strict=True):
                for k, v in computed.items():
                    if isinstance(v, (float, np.floating)):
                        self.assertAlmostEqual(float(actual[k]), v, places=10)
                    else:
                        self.assertEqual(actual[k], str(v))

    def test_raw_record_export_and_profile_replay(self):
        directory = ROOT / "data/hyser/2.0.0/random_dataset/subject18_session1"
        if not (directory / "random_raw_sample2.dat").exists():
            self.skipTest("Run the --example download to verify the two raw recordings")
        model = str(RESULTS / "calibrator.npz")
        with TemporaryDirectory() as tmp:
            profile, trace = Path(tmp) / "wearer.npz", Path(tmp) / "trace.csv"
            fitted = subprocess.run([sys.executable, str(ROOT / "scripts/calibrate_wearer.py"), "--model", model,
                                     "--emg", str(directory / "random_raw_sample1"), "--labels", str(LABELS),
                                     "--output", str(profile)], check=True, text=True, capture_output=True)
            self.assertIn("122 force readings", fitted.stdout)
            subprocess.run([sys.executable, str(ROOT / "scripts/predict_wearable.py"), "--model", model,
                            "--profile", str(profile), "--trace", str(trace)], cwd=ROOT, check=True, capture_output=True)
            with trace.open() as stream:
                rows = list(csv.DictReader(stream))
            with np.load(RESULTS / "replay.npz") as data:
                at, y = read_measurements(LABELS)
                session = CalibrationModel.load(model).start()
                session.add_pairs(*match_windows(data["support_ends"], data["support_x"], at, y))
                expected = session.fit().predict(data["query_x"])
                np.testing.assert_allclose(np.array([float(r["calibrated_v"]) for r in rows]).reshape(-1, 5),
                                           expected, rtol=1e-10, atol=1e-12)
                np.testing.assert_array_equal([float(r["time_s"]) for r in rows[::5]], data["time_s"])


if __name__ == "__main__":
    unittest.main()
