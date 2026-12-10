import unittest
from unittest.mock import patch

import numpy as np

from reproduce_random import FINGERS, HISTORY, TRIM
from sequence_models import SEQUENCE_MODELS, fit_sequence, predict_force
from within_subject_models import score_session


class WithinSubjectTests(unittest.TestCase):
    def test_fixed_schedule_uses_final_epoch_and_validation_can_select_an_earlier_one(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(20, HISTORY, 3))
        y = rng.normal(size=(20, len(FINGERS)))
        mean, sd = y.mean(axis=0), y.std(axis=0, ddof=1)
        snapshots = []

        def validate(predict):
            snapshots.append(predict(x[:2]))
            return len(snapshots)

        with patch("sequence_models.EPOCHS", 2):
            best, best_epoch = fit_sequence("transformer", [(x, y)], validate, mean, sd, 17, "cpu")
            last, last_epoch = fit_sequence("transformer", [(x, y)], None, mean, sd, 17, "cpu")
        self.assertEqual((best_epoch, last_epoch), (1, 2))
        self.assertFalse(np.allclose(snapshots[0], snapshots[1]))
        np.testing.assert_allclose(predict_force(best, mean, sd, x[:2]), snapshots[0])
        np.testing.assert_allclose(predict_force(last, mean, sd, x[:2]), snapshots[1])

    def test_training_excludes_the_held_out_trial_and_scores_its_exact_timestamps(self):
        length = 2 * TRIM + HISTORY + 4
        time = np.arange(length)
        endpoints = time[TRIM + HISTORY - 1:-TRIM]
        features = [np.column_stack((np.full(length, trial), time)) for trial in range(5)]
        targets = [100 * trial + endpoints[:, None] + np.arange(len(FINGERS)) for trial in range(5)]
        pca_trials, fits = [], []

        def fit_pca(training):
            pca_trials.append([int(emg[0, 0]) for emg in training])
            return np.zeros(2), np.ones(2), np.eye(2)

        def fit(name, training, validate, mean, sd, seed, device):
            ids = [int(x[0, 0, 0]) for x, _ in training]
            self.assertEqual(ids, pca_trials[-1])
            self.assertIsNone(validate)
            for trial, (_, y) in zip(ids, training, strict=True):
                np.testing.assert_array_equal(y, targets[trial])
            observed = np.concatenate([targets[i] for i in ids])
            np.testing.assert_allclose(mean, observed.mean(axis=0))
            np.testing.assert_allclose(sd, observed.std(axis=0, ddof=1))
            test, = set(range(5)).difference(ids)
            fits.append((test, name))
            return test, 15

        def predict(test, mean, sd, windows):
            np.testing.assert_array_equal(windows[:, -1, 1], endpoints)
            np.testing.assert_array_equal(windows[:, :, 0], test)
            return targets[test] + 1

        with (patch("within_subject_models.session_trials", return_value=(features, targets)),
              patch("reproduce_random.pca_from_training", side_effect=fit_pca),
              patch("within_subject_models.fit_sequence", side_effect=fit),
              patch("within_subject_models.predict_force", side_effect=predict)):
            rows = list(score_session(None, 1, 2, SEQUENCE_MODELS, 17, "cpu"))
        self.assertEqual(fits, [(t, name) for t in range(5) for name in SEQUENCE_MODELS])
        self.assertEqual(len(rows), 5 * len(FINGERS) * len(SEQUENCE_MODELS))
        self.assertTrue(all(r["n_windows"] == len(endpoints) and r["rmse_pct_mvc"] == 1 for r in rows))


if __name__ == "__main__":
    unittest.main()
