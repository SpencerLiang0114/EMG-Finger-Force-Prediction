import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluate_local_calibration import Inputs, LocalSetting, local_predictor, read_subject
from reproduce_random import EMG_HZ, FORCE_HZ, HISTORY, WINDOW


class LocalCalibrationTests(unittest.TestCase):
    def test_kernel_update_matches_reference_and_reverts_to_base_far_from_support(self):
        rng = np.random.default_rng(34)
        support = Inputs(np.array([[-1.0], [0.0], [1.0], [3.0]]), rng.normal(size=(4, 5)), None)
        query = Inputs(np.array([[1.0], [1000.0]]), rng.normal(size=(2, 5)), None)
        y = rng.normal(size=(4, 5))
        setting = LocalSetting(0.5, 0.33, 1)
        predict = local_predictor(support, y, setting)
        distances = (support.emg - support.emg.T)**2
        scale = 2 * np.median(distances) * setting.width**2
        gram = np.exp(-distances / scale)
        residual = y - setting.gain * support.mamba
        alpha = np.linalg.lstsq(gram + setting.penalty * np.eye(4), residual, rcond=None)[0]
        expected = setting.gain * query.mamba + np.exp(-(query.emg - support.emg.T)**2 / scale) @ alpha
        np.testing.assert_allclose(predict(query), expected)
        self.assertGreater(np.linalg.norm(predict(query)[0] - setting.gain * query.mamba[0]), 0.1)
        np.testing.assert_array_equal(predict(query)[1], setting.gain * query.mamba[1])

    def test_identical_support_windows_have_finite_predictions(self):
        support = Inputs(np.ones((8, 3)), np.zeros((8, 5)), None)
        setting = LocalSetting(0.5, 1, 2)
        predict = local_predictor(support, np.ones((8, 5)), setting)
        np.testing.assert_allclose(predict(support), 8 / (8 + setting.penalty))

    def test_replication_uses_its_own_session_and_only_the_first_five_seconds_for_fitting(self):
        root = Path("hyser")
        rng = np.random.default_rng(35)
        trials = {t: (rng.normal(size=(512, 3)), rng.normal(size=(1000, 5))) for t in range(1, 6)}
        pca = np.zeros(3), np.ones(3), np.eye(3)
        weights = rng.normal(size=(HISTORY * 3, 5))

        def read(path, subject, t, *, session):
            self.assertEqual((path, subject, session), (root, 18, 2))
            return trials[t]

        def mamba(windows):
            return np.tile(windows[:, -1, :1], (1, 5))

        with (patch("evaluate_local_calibration.read_trial", side_effect=read),
              patch("evaluate_local_calibration.mvc_scales", return_value=np.ones((2, 5))) as mvc):
            support, labels, _, scored = read_subject(root, 18, 2, pca, mamba, pca, weights)
            self.assertEqual(set(scored), {2, 3, 4, 5})
            mvc.assert_called_once_with(root / "mvc_dataset" / "subject18_session2")
            trials[1][0][5 * EMG_HZ // WINDOW:] = np.nan
            trials[1][1][5 * FORCE_HZ:] = np.nan
            other, new_labels, _, _ = read_subject(root, 18, 2, pca, mamba, pca, weights)
        self.assertEqual(len(labels), 236)
        for first, second in zip((*support, labels), (*other, new_labels), strict=True):
            np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
