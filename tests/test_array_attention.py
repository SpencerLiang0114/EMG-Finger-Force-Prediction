import csv
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import approx_fprime

from array_attention import array_features, electrode_groups, gate_design, gate_loss, gated_heads, signed_force
from evaluate_array_attention import personal_gates, personal_profile
from evaluate_directional_calibration import OPPOSITE_PENALTY, direction_penalties
from evaluate_sparse_calibration import fit_pairs
from evaluate_wearable import Trial
from sparse_calibration import CalibrationModel
from wearable_decoder import ELECTRODES, ForceDecoder


class ArrayAttentionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        n = 3 * len(ELECTRODES)
        self.base = ForceDecoder(ELECTRODES, rng.normal(size=n), rng.uniform(.5, 1.5, n),
                                 rng.normal(size=(n, 10)), rng.normal(size=10), 1., True)
        self.x = rng.normal(size=(23, n))
        self.y = rng.normal(size=(23, 5))

    def test_neutral_gate_and_each_grid_occlusion(self):
        physical = electrode_groups(ELECTRODES)
        mixed = electrode_groups(ELECTRODES, mixed=True)
        np.testing.assert_array_equal(np.bincount(4 * physical + mixed), np.ones(16))
        for groups in (physical, mixed):
            features = array_features(self.base, self.x, groups)
            design = gate_design(features, True)
            heads, shares = gated_heads(design, features, np.zeros((5, 5, 4)))
            np.testing.assert_allclose(shares, .25)
            np.testing.assert_allclose(signed_force(heads), self.base.predict(self.x), atol=1e-12)
            for g in range(4):
                columns = np.tile(groups == g, 3)
                masked = self.x.copy()
                masked[:, columns] = self.base.mean[columns]
                np.testing.assert_allclose(signed_force(heads - features.contribution[..., g]),
                                           self.base.predict(masked), atol=1e-12)

    def test_attention_gradient_for_shared_and_per_finger_dynamic_weights(self):
        features = array_features(self.base, self.x, electrode_groups(ELECTRODES))
        design = gate_design(features, True)
        for outputs in (1, 5):
            shape = (5, outputs, 4)
            start = np.random.default_rng(9).normal(scale=.1, size=shape).ravel()
            args = shape, design, features, self.y, np.linspace(.7, 1.3, 5)
            numerical = approx_fprime(start, lambda w: gate_loss(w, *args)[0], 1e-7)
            np.testing.assert_allclose(gate_loss(start, *args)[1], numerical, rtol=1e-4, atol=1e-5)

    def test_personal_profile_matches_existing_directional_calibration(self):
        masks = direction_penalties(ELECTRODES, OPPOSITE_PENALTY)
        precision = np.repeat([np.diag(m) for m in masks], 5, axis=0)
        model = CalibrationModel(self.base, precision, .03)
        original = fit_pairs(model, (self.x, self.y))
        dual = personal_profile(self.base, (self.x, self.y), model.strength)
        np.testing.assert_allclose(dual.weights, original.weights, atol=1e-12)
        np.testing.assert_allclose(dual.bias, original.bias, atol=1e-12)

    def test_personal_gates_use_only_paired_trial_one_samples(self):
        rng = np.random.default_rng(8)
        force = rng.normal(size=(2500, 5))
        features = rng.normal(size=(1260, self.x.shape[1]))
        trial = Trial(features, force, None)
        expected = personal_gates(self.base, trial, .03, np.ones(5))
        # Independent construction of the 5 Hz measurement and completed-window indices.
        force_rows = np.arange(0, 2500, 20)
        feature_rows = ((force_rows * 2048 // 100) // 40) - 21
        keep = feature_rows >= 0
        unused_force = np.ones(len(force), dtype=bool)
        unused_force[force_rows[keep]] = False
        unused_features = np.ones(len(features), dtype=bool)
        unused_features[feature_rows[keep]] = False
        force[unused_force] = np.nan
        features[unused_features] = np.nan
        actual = personal_gates(self.base, trial, .03, np.ones(5))
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])

    def test_all_sparse_baseline_trials_match_published_directional_scores(self):
        results = Path(__file__).resolve().parents[1] / "results"

        def key(row):
            return tuple(row[k] for k in ("fold", "subject", "session", "test_trial", "finger"))

        with (results / "directional_calibration/scores.csv").open() as stream:
            original = {key(r): r for r in csv.DictReader(stream)
                        if (r["protocol"], r["method"], r["calibration_s"]) == ("grouped", "prior_floor", "25")}
        with (results / "array_attention/scores.csv").open() as stream:
            scores = [r for r in csv.DictReader(stream) if (r["channels"], r["method"]) == ("16", "baseline")]
        self.assertEqual(len(scores), 800)
        for r in scores:
            previous = original.pop(key(r))
            for k in ("rmse_pct_mvc", "rmse_v"):
                self.assertAlmostEqual(float(previous[k]), float(r[k]), places=10)
        self.assertFalse(original)


if __name__ == "__main__":
    unittest.main()
