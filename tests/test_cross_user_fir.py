import unittest

import numpy as np
from scipy import linalg

from cross_user_fir import BUDGETS, calibration_prefix, fit_affine, metrics, truncated_fir
from reproduce_random import EMG_HZ, FINGERS, FORCE_HZ, HISTORY, WINDOW


class CrossUserFirTests(unittest.TestCase):
    def test_constant_force_preserves_absolute_errors_and_marks_r2_undefined(self):
        actual = np.column_stack((np.zeros(100), np.full(100, .1), np.arange(100.)))
        prediction = actual + [0., 1., 0.]
        with np.errstate(divide="raise", invalid="raise"):
            rmse, mae, r2 = metrics(prediction, actual)
        np.testing.assert_allclose(rmse, [0, 1, 0])
        np.testing.assert_allclose(mae, [0, 1, 0])
        np.testing.assert_array_equal(r2, [np.nan, np.nan, 1])

    def test_calibration_is_independent_of_everything_after_the_prefix(self):
        rng = np.random.default_rng(12)
        emg = rng.normal(size=(25 * EMG_HZ // WINDOW, 3))
        force = rng.normal(size=(25 * FORCE_HZ, len(FINGERS)))
        pca = (np.zeros(3), np.ones(3), np.eye(3))
        weights = rng.normal(size=(3 * HISTORY, len(FINGERS)))
        for seconds, count in zip(BUDGETS, (31, 236, 492, 1260), strict=True):
            with self.subTest(seconds=seconds):
                prediction, actual = calibration_prefix(emg, force, pca, weights, seconds)
                self.assertEqual(prediction.shape, (count, len(FINGERS)))
                self.assertEqual(actual.shape, prediction.shape)
                changed_emg, changed_force = emg.copy(), force.copy()
                changed_emg[seconds * EMG_HZ // WINDOW:] = np.nan
                changed_force[seconds * FORCE_HZ:] = np.nan
                other = calibration_prefix(changed_emg, changed_force, pca, weights, seconds)
                np.testing.assert_array_equal(other[0], prediction)
                np.testing.assert_array_equal(other[1], actual)

    def test_accumulated_gram_matches_direct_truncated_svd(self):
        rng = np.random.default_rng(13)
        u, _ = np.linalg.qr(rng.normal(size=(40, 5)))
        v, _ = np.linalg.qr(rng.normal(size=(5, 5)))
        design = (u * [10, 3, 0.51, 0.49, 0.001]) @ v.T
        target = rng.normal(size=(40, len(FINGERS)))
        expected, _, rank, _ = linalg.lstsq(design, target, cond=0.05, lapack_driver="gelsd")
        gram = design[:20].T @ design[:20] + design[20:].T @ design[20:]
        cross = design[:20].T @ target[:20] + design[20:].T @ target[20:]
        weights, kept = truncated_fir(gram, cross)
        self.assertEqual(kept, rank)
        np.testing.assert_allclose(weights, expected, rtol=1e-10, atol=1e-10)

    def test_affine_prior_leaves_correct_predictions_unchanged(self):
        rng = np.random.default_rng(14)
        base = rng.normal(size=(31, len(FINGERS)))
        sd = base.std(axis=0)
        gain, offset = fit_affine(base, base, sd, penalty=10)
        np.testing.assert_array_equal(gain, np.ones(len(FINGERS)))
        np.testing.assert_array_equal(offset, np.zeros(len(FINGERS)))
        true_gain = np.array([0.5, 0.8, 1.0, 1.2, 1.5])
        true_offset = np.array([-0.4, 0.2, 0.0, -0.1, 0.3])
        gain, offset = fit_affine(base, base * true_gain + true_offset, sd, penalty=1e-10)
        np.testing.assert_allclose(gain, true_gain)
        np.testing.assert_allclose(offset, true_offset, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
