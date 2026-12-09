import csv
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from cross_user_fir import SCORED, TEST, TRAIN, VALIDATION, trial_metrics
from evaluate_sparse_calibration import (compressed_measurements, paired_summaries, scheduled_measurements,
                                         sparse_pairs, wearer_precision)
from evaluate_wearable import Trial, grouped_folds
from force_signal import EMG_HZ, FINGERS, FORCE_HZ, WINDOW, windowed_force
from recording_io import read_measurements, read_volts
from reproduce_random import force_targets, mvc_scales
from sparse_calibration import CalibrationModel, match_windows
from wearable_decoder import EMGStream, ForceDecoder, read_emg


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/sparse_calibration"


class SparseCalibrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(24)
        self.base = ForceDecoder(("a", "b"), rng.normal(size=6), rng.uniform(0.5, 1.5, 6),
                                 rng.normal(size=(6, 5)), rng.normal(size=5), 10.0)
        factors = rng.normal(size=(5, 7, 7))
        self.model = CalibrationModel(self.base, factors.transpose(0, 2, 1) @ factors + np.eye(7), 0.1)

    def test_incremental_fit_matches_independent_augmented_least_squares(self):
        rng = np.random.default_rng(48)
        x, y = rng.normal(size=(34, 6)), rng.normal(size=(34, 5))
        base = self.base.predict(x)
        session = self.model.start()
        design = np.column_stack(((x - self.base.mean) / self.base.scale, np.ones(len(x))))
        session.add_pairs(x[:2], y[:2])
        session.fit()  # Fitting an intermediate profile must preserve the accumulated statistics.
        session.add_pairs(x[2:], y[2:])
        fit = session.fit()
        for f, precision in enumerate(self.model.precision):
            prior = np.linalg.cholesky(precision).T * np.sqrt(len(x) * self.model.strength)
            delta = np.linalg.lstsq(np.vstack((design, prior)), np.r_[y[:, f] - base[:, f], np.zeros(7)],
                                    rcond=None)[0]
            np.testing.assert_allclose(fit.predict(x)[:, f], base[:, f] + design @ delta)
        self.assertEqual(session.used, len(x))
        np.testing.assert_array_equal(self.base.predict(x), base)
        with TemporaryDirectory() as tmp:
            bundle, profile = Path(tmp) / "calibrator.npz", Path(tmp) / "profile.npz"
            self.model.save(bundle)
            loaded = CalibrationModel.load(bundle)
            np.testing.assert_array_equal(loaded.precision, self.model.precision)
            np.testing.assert_array_equal(loaded.base.predict(x), base)
            fit.save(profile)
            np.testing.assert_array_equal(ForceDecoder.load(profile).predict(x), fit.predict(x))
            with self.assertRaisesRegex(ValueError, "sparse calibration model"):
                CalibrationModel.load(profile)
        with self.assertRaisesRegex(ValueError, "positive definite"):
            CalibrationModel(self.base, -self.model.precision, 1)

    def test_matching_uses_completed_histories_and_expires_at_one_stride(self):
        ends = np.array([840, 880, 1680])
        x = np.arange(3)[:, None]
        at = np.array([839, 840, 879, 880, 919, 920, 1679, 1680, 1719, 1720])
        paired_x, paired_y = match_windows(ends, x, at, at[:, None])
        np.testing.assert_array_equal(paired_x.ravel(), [0, 0, 1, 1, 2, 2])
        np.testing.assert_array_equal(paired_y.ravel(), [840, 879, 880, 919, 1680, 1719])

    def test_prior_floor_anchors_short_fits_and_recovers_the_original_fit_at_and_above_it(self):
        rng = np.random.default_rng(19)
        x, y = rng.normal(size=(18, 6)), rng.normal(size=(18, 5))
        model = replace(self.model, min_prior_pairs=12)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibrator.npz"
            model.save(path)
            session = CalibrationModel.load(path).start()
        original = self.model.start()
        design = np.column_stack(((x - self.base.mean) / self.base.scale, np.ones(len(x))))
        residual = y - self.base.predict(x)
        start = 0
        for count in (4, 12, 18):
            for fit in (session, original):
                fit.add_pairs(x[start:count], y[start:count])
            profile = session.fit()
            if count < model.min_prior_pairs:
                for finger, precision in enumerate(model.precision):
                    prior = np.sqrt(model.min_prior_pairs * model.strength) * np.linalg.cholesky(precision).T
                    delta = np.linalg.lstsq(np.vstack((design[:count], prior)),
                                            np.r_[residual[:count, finger], np.zeros(len(prior))], rcond=None)[0]
                    np.testing.assert_allclose(profile.predict(x)[:, finger],
                                               self.base.predict(x)[:, finger] + design @ delta)
            else:
                np.testing.assert_array_equal(profile.predict(x), original.fit().predict(x))
            start = count

    def test_arbitrary_packet_boundaries_and_short_gap_match_separate_recordings(self):
        rng = np.random.default_rng(31)
        live, batch = self.model.start(), self.model.start()
        count = 0
        # The first force after the nine-sample gap would match stale EMG if the join kept its last feature.
        for first, length in ((0, 966), (975, 1080)):
            raw = rng.normal(size=(length, 2))
            at = first + np.array([0, 1, 839, 840, 841, 864, 879, 880, 959, 960, 964])
            y = rng.normal(size=(len(at), 5))
            ends, x = EMGStream(2).push(raw, first)
            batch.add_pairs(*match_windows(ends, x, at, y))
            cuts = (0, 839, 840, 843, 864, 884, length)
            for a, b in zip(cuts, cuts[1:]):
                keep = (at >= first + a) & (at < first + b)
                live.push(raw[a:b], first + a, at[keep], y[keep])
            count += len(at)
        self.assertEqual((live.used, live.skipped), (batch.used, count - batch.used))
        np.testing.assert_allclose(live.fit().weights, batch.fit().weights)

    def test_rejected_measurements_leave_the_packet_available_for_retry(self):
        raw = np.random.default_rng(17).normal(size=(976, 2))
        at = np.array([840, 901])
        y = np.ones((2, 5))
        session = self.model.start()
        session.push(raw[:800], 0)
        for samples, values in (([799, 840], y), ([840, 976], y), ([840, 840], y), ([901, 840], y),
                               ([840.5, 901], y), (at, y[:, :4]), (at, np.full((2, 5), np.nan))):
            with self.assertRaises(ValueError):
                session.push(raw[800:], 800, samples, values)
        with self.assertRaisesRegex(ValueError, "No force measurements"):
            session.fit()
        reference = self.model.start()
        reference.push(raw, 0, at, y)
        session.push(raw[800:], 800, at, y)
        np.testing.assert_allclose(session.fit().weights, reference.fit().weights)
        self.assertEqual((session.used, session.skipped), (2, 0))

    def test_sparse_fit_cannot_see_unscheduled_or_future_force_measurements(self):
        rng = np.random.default_rng(6)
        x, force = rng.normal(size=(1260, 6)), rng.normal(size=(2500, 5))
        x5, y5 = sparse_pairs(Trial(x, force, None), 5, 5)
        x25, y25 = sparse_pairs(Trial(x, force, None), 25, 5)
        self.assertEqual((len(y5), len(y25)), (22, 122))
        masked = np.full_like(force, np.nan)
        masked[:500:20] = force[:500:20]
        x[236:] = np.nan
        other_x, other_y = sparse_pairs(Trial(x, masked, None), 5, 5)
        np.testing.assert_array_equal(other_x, x5)
        np.testing.assert_array_equal(other_y, y5)
        np.testing.assert_array_equal(x25[:len(x5)], x5)

    def test_short_and_spread_schedules_include_the_same_number_of_distinct_histories(self):
        ends = WINDOW * np.arange(21, 1281)
        force = np.zeros((2500, 5))
        regular, _ = scheduled_measurements(force, 25, 5)
        compressed, _ = compressed_measurements(force)
        np.testing.assert_array_equal(regular[:4], compressed[:4])
        self.assertLess(compressed[-1], 5 * EMG_HZ)
        for at in (regular, compressed):
            ids, _ = match_windows(ends, ends, at, at)
            self.assertEqual((len(at), len(ids), len(np.unique(ids))), (125, 122, 122))

    def test_prior_learns_a_different_direction_of_variation_for_each_finger(self):
        base = ForceDecoder(("a", "b"), np.zeros(6), np.ones(6), np.zeros((6, 5)), np.zeros(5), 10.0)
        x = np.vstack((np.eye(6), -np.eye(6)))
        training = [[SimpleNamespace(scored_x=x, scored_v=amplitude * x[:, :5])] for amplitude in (1, 2, 3)]
        precisions = wearer_precision(base, training)
        for f, p in enumerate(precisions):
            self.assertEqual(np.argmin(np.diag(p)), f)
            np.testing.assert_array_less(0, np.linalg.eigvalsh(p))

    def test_csv_maps_named_fingers_and_rejects_ambiguous_times(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "measured.csv"
            header = "index_v,thumb_v,emg_sample,middle_v,ring_v,little_v\n"
            row = "2,1,840,3,4,5\n"
            path.write_text(header + row)
            at, y = read_measurements(path)
            np.testing.assert_array_equal(at, [840])
            np.testing.assert_array_equal(y, [[1, 2, 3, 4, 5]])
            path.write_text(header + row + row)
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                read_measurements(path)

    def test_shipped_csv_and_calibration_command_reproduce_held_out_scores(self):
        data = ROOT / "data/hyser/2.0.0"
        directory = data / "random_dataset/subject18_session1"
        if not (directory / "random_raw_sample2.dat").exists():
            self.skipTest("Run the --example download to check the sparse calibration command")
        csv_path = RESULTS / "subject18_s1_t1_5hz.csv"
        force = read_volts(directory / "random_force_sample1", FORCE_HZ, len(FINGERS))
        for actual, expected in zip(read_measurements(csv_path), scheduled_measurements(force, 25, 5), strict=True):
            np.testing.assert_array_equal(actual, expected)
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "profile.npz"
            result = subprocess.run([sys.executable, str(ROOT / "scripts/calibrate_wearer.py"),
                                     "--emg", str(directory / "random_raw_sample1.hea"), "--labels", str(csv_path),
                                     "--model", str(RESULTS / "calibrator.npz"), "--output", str(target)],
                                    check=True, capture_output=True, text=True)
            self.assertIn("122 force readings", result.stdout)
            profile = ForceDecoder.load(target)
        raw = read_emg(directory, 2, profile.electrodes)
        ends, x = EMGStream(len(profile.electrodes)).push(raw, 0)
        force = read_volts(directory / "random_force_sample2", FORCE_HZ, len(FINGERS))
        scales = mvc_scales(data / "mvc_dataset/subject18_session1")
        observed = windowed_force(force)
        keep = np.isin(ends // WINDOW - 1, np.arange(len(observed))[SCORED])
        values = trial_metrics(profile.predict(x[keep]), observed[SCORED], force_targets(force, scales)[SCORED], scales)
        with (RESULTS / "scores.csv").open() as stream:
            rows = {r["finger"]: r for r in csv.DictReader(stream) if
                    (r["protocol"], r["subject"], r["session"], r["test_trial"], r["selected"],
                     r["calibration_s"], r["force_hz"]) == ("reference", "18", "1", "2", "True", "25", "5")}
        self.assertEqual(set(rows), set(FINGERS))
        for f, finger in enumerate(FINGERS):
            for metric, vector in values.items():
                self.assertAlmostEqual(float(rows[finger][metric]), vector[f], places=9)

    def test_evidence_preserves_legacy_scores_and_reconstructs_paired_comparisons(self):
        fields = ("protocol", "fold", "subject", "session", "test_trial", "finger", "calibration_s")
        metrics = ("rmse_v", "mae_v", "r2_v", "rmse_pct_mvc", "mae_pct_mvc", "r2_pct_mvc")
        with (ROOT / "results/wearable/scores.csv").open() as stream:
            original = {tuple(r[k] for k in fields): [float(r[k]) for k in metrics] for r in csv.DictReader(stream)
                        if r["channels"] == "16" and r["method"] in ("fresh", "population")}
        records = []
        with (RESULTS / "scores.csv").open() as stream:
            for r in csv.DictReader(stream):
                if r["method"] in ("dense", "population"):
                    expected = original.pop(tuple(r[k] for k in fields))
                    np.testing.assert_allclose([float(r[k]) for k in metrics], expected, rtol=1e-8, atol=1e-10)
                records.append(dict(protocol=r["protocol"], subject=int(r["subject"]), session=int(r["session"]),
                                    test_trial=int(r["test_trial"]), finger=r["finger"], method=r["method"],
                                    calibration_s=int(r["calibration_s"]),
                                    force_hz=int(r["force_hz"]) if r["force_hz"] else None,
                                    selected=r["selected"] == "True", rmse_pct_mvc=float(r["rmse_pct_mvc"])))
        self.assertFalse(original)
        for file, computed in zip(("paired.csv", "schedule.csv"), paired_summaries(records), strict=True):
            with (RESULTS / file).open() as stream:
                for row, expected in zip(csv.DictReader(stream), computed, strict=True):
                    for k, v in expected.items():
                        if isinstance(v, (float, np.floating)):
                            self.assertAlmostEqual(float(row[k]), v, places=10)
                        else:
                            self.assertEqual(row[k], str(v))

    def test_reported_priors_match_validation_minima_and_declared_participant_splits(self):
        with (RESULTS / "selections.csv").open() as stream:
            grid = list(csv.DictReader(stream))
        splits = [(TRAIN, VALIDATION, TEST), *grouped_folds()]
        winners = {}
        for fold, split in enumerate(splits):
            rows = [r for r in grid if int(r["fold"]) == fold]
            self.assertEqual(len(rows), 8)
            for r in rows:
                for field, people in zip(("train", "validation", "test"), split, strict=True):
                    self.assertEqual(list(map(int, r[field].split())), list(people))
            winner, = [r for r in rows if r["selected"] == "True"]
            self.assertEqual(winner, min(rows, key=lambda r: float(r["validation_rmse_v"])))
            winners[fold] = winner["prior"]
        with (RESULTS / "scores.csv").open() as stream:
            for r in csv.DictReader(stream):
                self.assertEqual(r["selected"] == "True", r["method"] == winners[int(r["fold"])])
                self.assertIn(int(r["subject"]), splits[int(r["fold"])][2])


if __name__ == "__main__":
    unittest.main()
