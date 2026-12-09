import unittest

import numpy as np

from compare_models import histories
from cross_user_fir import SCORED, calibration_target
from evaluate_spatial_calibration import SECONDS, Setting, fit_weights, offsets, score, shift_features, view_predictions
from reproduce_random import EMG_HZ, FORCE_HZ, HISTORY, WINDOW


class SpatialCalibrationTests(unittest.TestCase):
    def test_shifts_clip_at_each_array_edge_in_each_feature_block(self):
        features = np.arange(1024)[None, :]
        np.testing.assert_array_equal(shift_features(features, 0, 0), features)
        for dr, dc in offsets(2):
            actual = shift_features(features, dr, dc).reshape(16, 8, 8)
            for block in range(16):
                expected = [[64 * block + 8 * min(7, max(0, r + dr)) + min(7, max(0, c + dc))
                             for c in range(8)] for r in range(8)]
                np.testing.assert_array_equal(actual[block], expected)

    def test_prefix_isolated_and_scored_histories_end_at_benchmark_timestamps(self):
        rng = np.random.default_rng(31)
        features = rng.normal(size=(1280, 1024))
        force = rng.normal(size=(2500, 5))
        pca = np.zeros(1024), np.ones(1024), np.eye(1024, 5)
        shifts = ((0, 0), (-1, 1))

        def predict(windows):
            return windows.mean(axis=1)

        prefix = view_predictions(features, shifts, pca, predict, prefix=True)
        labels = calibration_target(force, SECONDS)
        self.assertEqual(prefix.shape, (2, 236, 5))
        self.assertEqual(labels.shape, prefix.shape[1:])
        scored = view_predictions(features, shifts, pca, predict, prefix=False)
        self.assertEqual(scored.shape, (2, 1060, 5))
        np.testing.assert_array_equal(scored[0], predict(histories(features[:, :5])))
        np.testing.assert_array_equal(histories(features[:, :5])[:, -1], features[SCORED, :5])

        features[SECONDS * EMG_HZ // WINDOW:] = np.nan
        force[SECONDS * FORCE_HZ:] = np.nan
        np.testing.assert_array_equal(view_predictions(features, shifts, pca, predict, prefix=True), prefix)
        np.testing.assert_array_equal(calibration_target(force, SECONDS), labels)

    def test_ridge_matches_augmented_least_squares_and_uses_one_weight_per_shift(self):
        rng = np.random.default_rng(32)
        views = rng.normal(size=(9, 31, 5))
        sd = np.linspace(0.05, 0.2, 5)
        labels = rng.normal(size=(31, 5))
        penalty = 10
        design = (views.transpose(1, 2, 0) / sd[None, :, None]).reshape(-1, 9)
        shrink = np.sqrt(9 * penalty) * np.eye(9)
        prior = np.full(9, 1 / 9)
        expected = np.linalg.lstsq(np.vstack((design, shrink)),
                                   np.r_[(labels / sd).ravel(), shrink @ prior], rcond=None)[0]
        np.testing.assert_allclose(fit_weights(views, labels, sd, penalty), expected)
        np.testing.assert_allclose(fit_weights(views, views.mean(0), sd, penalty), prior)

    def test_uniform_control_ignores_prefix_and_personalized_scores_use_prefix_only(self):
        rng = np.random.default_rng(33)
        shifts = offsets(1)
        prefix = rng.normal(size=(9, 236, 5))
        labels = rng.normal(size=(236, 5))
        views = rng.normal(size=(9, 34, 5))
        sd = np.ones(5)
        for setting in (Setting("uniform_shifts", 1), Setting("spatial_ridge", 1, 10)):
            if setting.penalty is None:
                calibration = np.full_like(prefix, np.nan), np.full_like(labels, np.nan)
                expected, count = views.mean(0), 0
            else:
                calibration = prefix, labels
                weights = fit_weights(prefix, labels, sd, setting.penalty)
                expected, count = np.einsum("s,stf->tf", weights, views), len(labels)
            measured = expected + 0.03
            trial = views, measured, measured * 100
            data = {15: (*calibration, np.ones((2, 5)), {2: trial})}
            rows = list(score(data, shifts, setting, sd))
            self.assertTrue(all(r["calibration_windows"] == count and r["context"] == HISTORY for r in rows))
            np.testing.assert_allclose([r["rmse_v"] for r in rows], 0.03)
            np.testing.assert_allclose([r["rmse_pct_mvc"] for r in rows], 3)


if __name__ == "__main__":
    unittest.main()
