import csv
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from calibration_hybrid import (
    Features,
    Support,
    adapt_update,
    calibrate_hybrid,
    guarded_blocks,
    personal_fractions,
    sparse_histories,
    wearer_update_moments,
)
from cross_user_fir import SCORED
from evaluate_hybrid_day_transfer import calibrated_volts, fit_output_calibration
from evaluate_sparse_calibration import sparse_pairs
from evaluate_update_weights import UpdateCase, fit_rules
from evaluate_wearable import Trial, grouped_folds
from force_signal import FINGERS, FORCE_HZ, HISTORY, WINDOW, windowed_force
from recording_io import read_volts
from reproduce_random import force_targets, mvc_scales, percent_mvc
from wearable_decoder import ELECTRODES, EMGStream, read_emg

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/calibration_hybrid"


class HybridCalibrationTests(unittest.TestCase):
    def test_sparse_readings_match_the_baseline_and_ignore_all_other_force(self):
        rng = np.random.default_rng(18)
        features = rng.normal(size=(1260, 2))
        force = rng.normal(size=(2500, 5))
        for seconds, count in ((0, 0), (5, 22), (25, 122)):
            trial = Trial(features, force, None)
            x, y, ends = sparse_histories(trial, seconds)
            self.assertEqual(len(y), count)
            baseline_x, baseline_y = sparse_pairs(trial, seconds, 5)
            np.testing.assert_array_equal(x, baseline_x)
            np.testing.assert_array_equal(y, baseline_y)
            changed = rng.normal(size=force.shape)
            changed[:seconds * FORCE_HZ:20] = force[:seconds * FORCE_HZ:20]
            again = sparse_histories(trial._replace(force=changed), seconds)
            for before, after in zip((x, y, ends), again, strict=True):
                np.testing.assert_array_equal(before, after)

    def test_personal_weights_use_disjoint_out_of_fit_histories_and_the_anchored_solution(self):
        count = 22
        ends = (np.arange(count) * 10 + HISTORY) * WINDOW
        covered = []
        for train, hold in guarded_blocks(ends):
            self.assertGreaterEqual(np.abs(ends[train, None] - ends[hold]).min(), HISTORY * WINDOW)
            covered.extend(hold)
        self.assertEqual(sorted(covered), list(range(count)))
        sd = np.arange(1., 6.)
        linear = np.tile(sd, (count, 1))
        neural = np.zeros_like(linear)
        truth = np.array([0., .2, .5, .8, 1.])
        support = Support(Features(linear, neural, neural), linear * truth, ends)
        prior = np.linspace(.8, .2, 5)
        with patch("calibration_hybrid.PersonalBranches.fit") as fit:
            fit.return_value.predict.side_effect = lambda x: (x.pooled, x.base)
            w = personal_fractions(None, support, sd, 10., prior)
        np.testing.assert_allclose(w, (5 * prior + count * truth) / (5 + count))
        np.testing.assert_array_equal(personal_fractions(None, None, sd, 10., prior), prior)

    def test_calibration_rejects_nonvector_or_unordered_unsigned_sample_ends(self):
        x = np.zeros((2, HISTORY, len(ELECTRODES)))
        y = np.zeros((2, len(FINGERS)))
        for ends in (np.array(1200), np.array([1600, 1200], dtype=np.uint64)):
            with self.assertRaises(ValueError):
                calibrate_hybrid(RESULTS, 5, 5, x, y, ends)

    def test_learned_alpha_recovers_off_grid_weights_and_both_bounds(self):
        rng = np.random.default_rng(41)
        truth = np.array([0., .1234, .5123, .8678, 1.])
        scales = rng.uniform(.5, 2., (2, 5))
        cases = []
        for _ in range(4):
            base, delta = rng.normal(size=(2, 4, 19, 5))
            y = percent_mvc(base + truth * delta, scales)
            cases.append(UpdateCase(base, delta, y, scales, (truth, np.ones(5))))
        coarse, fine, continuous, _ = fit_rules(cases)
        np.testing.assert_allclose(coarse * 4, np.round(coarse * 4))
        np.testing.assert_allclose(fine, np.round(truth, 2))
        np.testing.assert_allclose(continuous, truth, atol=1e-6)
        for case in cases:
            self.assertLess(case.rmse(continuous).mean(), case.rmse(fine).mean())

    def test_adaptive_alpha_uses_only_guarded_support_and_falls_back_without_a_correction(self):
        count = 22
        ends = (np.arange(count) * 10 + HISTORY) * WINDOW
        prior = np.full(5, .5)
        truth = np.array([.25, .43, .6, .75, 1.])
        delta = np.ones((count, 5))
        delta[:, 0] = 0.
        zeros = np.zeros_like(delta)
        support = Support(Features(delta, zeros, zeros), delta * truth, ends)
        with patch("calibration_hybrid.PersonalBranches.fit") as fit:
            fit.return_value.predict.side_effect = lambda x: (2 * x.pooled, x.base)
            model = fit.return_value
            model.base.predict.side_effect = np.zeros_like
            moments = wearer_update_moments(model, support, np.ones(5), 10.)
            # The first finger's personal correction is identically zero.
            expected = truth.copy()
            expected[0] = prior[0]
            np.testing.assert_allclose(adapt_update(prior, moments, .3), .7 * prior + .3 * expected)
            for call, (train, _) in zip(fit.call_args_list, guarded_blocks(ends), strict=True):
                np.testing.assert_array_equal(call.args[1].ends, ends[train])

    def test_returning_wearer_branch_gains_and_direction_specific_voltage_units(self):
        rng = np.random.default_rng(7)
        branches = rng.normal(size=(80, 5, 2))
        gains = rng.uniform(.3, 2., (5, 2))
        offset = rng.normal(size=5)
        y = (branches * gains).sum(axis=2) + offset
        sd = np.arange(1., 6.)
        fitted = fit_output_calibration(branches, y, sd, "branch_affine", 0.)
        np.testing.assert_allclose(fitted, np.column_stack((gains, offset)), atol=1e-9)
        scales = np.stack((sd, sd + .5))
        np.testing.assert_allclose(percent_mvc(calibrated_volts(branches, fitted, scales), scales), y)
        shared = fit_output_calibration(branches, 2. * branches.sum(axis=-1) - offset, sd, "affine", 0.)
        np.testing.assert_allclose(shared[:, :2], 2., atol=1e-10)
        np.testing.assert_allclose(shared[:, 2], -offset, atol=1e-10)

    def test_encoder_splits_and_all_directional_controls_reproduce_the_original(self):
        for fold, (train, valid, test) in enumerate(grouped_folds(), 1):
            with np.load(RESULTS / f"encoder_{fold}.npz") as model:
                self.assertEqual(tuple(model["train"]), train)
            self.assertFalse(set(train) & (set(valid) | set(test)))
        def key(r):
            return tuple(r[k] for k in ("subject", "session", "test_trial", "calibration_s", "finger"))
        with (ROOT / "results/directional_calibration/scores.csv").open() as f:
            reference = {key(r): float(r["rmse_pct_mvc"]) for r in csv.DictReader(f) if r["protocol"] == "grouped"
                         and (r["calibration_s"], r["method"]) in (("0", "directional_population"),
                                                                   ("5", "prior_floor"), ("25", "prior_floor"))}
        with (RESULTS / "scores.csv").open() as f:
            measured = {key(r): float(r["rmse_pct_mvc"]) for r in csv.DictReader(f) if r["model"] == "directional"}
        self.assertEqual(len(reference), 2400)
        self.assertEqual(reference.keys(), measured.keys())
        np.testing.assert_allclose(list(reference.values()), [measured[k] for k in reference], atol=1e-9, rtol=0)

    def test_alpha_experiment_reproduces_both_controls_on_all_held_out_trials(self):
        controls = {"equal": "full", "update_finger": "update_finger"}
        def key(r, method):
            return method, *(r[k] for k in ("subject", "session", "calibration_s", "test_trial", "finger"))
        with (RESULTS / "scores.csv").open() as f:
            expected = {key(r, controls[r["model"]]): float(r["rmse_pct_mvc"]) for r in csv.DictReader(f)
                        if r["model"] in controls and r["calibration_s"] != "0"}
        with (RESULTS / "update_scores.csv").open() as f:
            actual = {key(r, r["method"]): float(r["rmse_pct_mvc"]) for r in csv.DictReader(f)
                      if r["method"] in controls.values()}
        self.assertEqual(len(actual), 3200)
        self.assertEqual(actual.keys(), expected.keys())
        np.testing.assert_allclose(list(actual.values()), [expected[k] for k in actual], rtol=0, atol=2e-5)

    def test_released_personal_and_update_profiles_replay_the_original_raw_trial(self):
        root = ROOT / "data/hyser/2.0.0"
        directory = root / "random_dataset/subject18_session1"
        if not (directory / "random_raw_sample2.dat").exists():
            self.skipTest("The raw-record replay uses the --example download")
        trials = []
        for t in (1, 2):
            _, x = EMGStream().push_histories(read_emg(directory, t), 0)
            y = read_volts(directory / f"random_force_sample{t}", FORCE_HZ, len(FINGERS))
            trials.append(Trial(x, y, windowed_force(y)[SCORED]))
        scales = mvc_scales(root / "mvc_dataset/subject18_session1")
        actual = force_targets(trials[1].force, scales)[SCORED]
        with (RESULTS / "scores.csv").open() as f:
            reference = {(r["model"], int(r["calibration_s"]), r["finger"]): float(r["rmse_pct_mvc"])
                         for r in csv.DictReader(f) if (r["subject"], r["session"], r["test_trial"]) == ("18", "1", "2")}
        with (RESULTS / "update_scores.csv").open() as f:
            reference.update({(r["method"], int(r["calibration_s"]), r["finger"]): float(r["rmse_pct_mvc"])
                              for r in csv.DictReader(f) if (r["subject"], r["session"], r["test_trial"]) == ("18", "1", "2")
                              and r["method"] != "update_finger"})
        for seconds, gate in ((0, "selected"), (5, "personal"), (5, "update_finger"), (25, "amplitude"),
                              (5, "update_grid01"), (5, "update_continuous"), (25, "update_adaptive"),
                              (25, "update_rotated")):
            x, y, ends = sparse_histories(trials[0], seconds)
            self.assertEqual(x.shape[1:], (HISTORY, len(ELECTRODES)))
            profile = calibrate_hybrid(RESULTS, 5, seconds, x, y, ends, gate=gate)
            predicted = profile.predict(trials[1].scored_x)
            np.testing.assert_allclose(profile.predict(trials[1].scored_x[0]), predicted[0], atol=1e-6)
            rmse = np.sqrt(((percent_mvc(predicted, scales) - actual)**2).mean(axis=0))
            np.testing.assert_allclose(rmse, [reference[gate, seconds, f] for f in FINGERS], atol=2e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
