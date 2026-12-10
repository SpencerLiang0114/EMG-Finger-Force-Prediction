import csv
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from evaluate_finger_hybrid import held_out_tables, session_predictions
from finger_hybrid import FIRTransformer, fir_fraction, fit_tables, predict_hybrid, trial_moments
from force_signal import FINGERS, HISTORY
from reproduce_random import TRIM


class FingerHybridTests(unittest.TestCase):
    def test_gate_interpolates_clamps_and_preserves_each_fingers_sign_at_the_endpoints(self):
        fir = np.array([-5., 20., 60., -9., -14.])
        neural = np.array([20., -5., -31., -4., 7.])
        table = np.tile(np.arange(9).reshape(3, 3) / 8, (len(FINGERS), 1, 1))
        table[3], table[4] = 1., 0.
        expected = np.array([3 / 8, 5 / 8, 1., 1., 0.])
        np.testing.assert_allclose(fir_fraction(fir, neural, table), expected)
        np.testing.assert_allclose(predict_hybrid(fir, neural, table), expected * fir + (1 - expected) * neural)
        batched = predict_hybrid(np.stack((fir, -fir)), np.stack((neural, -neural)), table)
        np.testing.assert_allclose(batched[0], -batched[1])
        with self.assertRaises(ValueError):
            predict_hybrid(fir, np.zeros((2, 5)), table)

    def test_fit_uses_mean_trial_rmse_and_recovers_an_amplitude_dependent_gate(self):
        rng = np.random.default_rng(9)
        fir, neural = rng.normal(0, 15, (2, 12, 160, 5))
        true_table = rng.uniform(.1, .9, (5, 3, 3))
        actual = predict_hybrid(fir, neural, true_table) + rng.normal(0, .35, fir.shape)
        adaptive = trial_moments(actual, fir, neural, adaptive=True)
        constant = trial_moments(actual, fir, neural, adaptive=False)
        coefficients = np.column_stack((np.ones(5), true_table.reshape(5, -1)))
        squared = np.einsum("fi,tfij,fj->tf", coefficients, adaptive, coefficients)
        direct = ((predict_hybrid(fir, neural, true_table) - actual)**2).mean(axis=1)
        np.testing.assert_allclose(squared, direct)
        _, _, fitted = fit_tables(constant, adaptive)
        np.testing.assert_allclose(fitted, true_table, atol=.03)

        # One loud trial favors FIR and three quieter trials favor the Transformer.
        # Pooled MSE chooses 16/43, while mean trial RMSE chooses zero.
        fir = np.broadcast_to(np.array([4., 3., 3., 3.])[:, None, None], (4, 10, 5)).copy()
        neural = np.zeros_like(fir)
        actual = np.zeros_like(fir)
        actual[0] = fir[0]
        const = trial_moments(actual, fir, neural, adaptive=False)
        varying = trial_moments(actual, fir, neural, adaptive=True)
        shared, per_finger, _ = fit_tables(const, varying)
        self.assertLess(shared, 5e-6)
        np.testing.assert_allclose(per_finger, 0., atol=5e-6)

    def test_gate_training_excludes_every_trial_and_both_sessions_of_the_scored_subject(self):
        subjects = np.array([2, 1, 3, 2, 3, 1])
        with patch("evaluate_finger_hybrid.fit_tables", side_effect=lambda a, b: (a, b)):
            folds = list(held_out_tables(subjects, subjects, subjects + 10))
        for subject, test, (a, b) in folds:
            np.testing.assert_array_equal(subjects[test], [subject, subject])
            np.testing.assert_array_equal(a, subjects[subjects != subject])
            np.testing.assert_array_equal(b, a + 10)

    def test_experts_train_on_four_whole_trials_and_predict_from_the_past_21_blocks(self):
        blocks = np.arange(2 * TRIM + HISTORY + 3)
        features = [np.stack((np.full_like(blocks, i), blocks), axis=-1) for i in range(5)]
        targets = [np.full((4, 5), i) for i in range(5)]
        seen = []

        def fit(trials, **kwargs):
            seen.append([int(x[0, 0]) for x, _ in trials])
            for x, y in trials:
                np.testing.assert_array_equal(y, targets[int(x[0, 0])])

            def last_block(windows):
                return np.repeat(windows[:, -1, 1:], len(FINGERS), axis=1)

            return FIRTransformer((np.zeros(2), np.ones(2), np.eye(2)), last_block, last_block)

        with (patch("evaluate_finger_hybrid.session_trials", return_value=(features, targets)),
              patch.object(FIRTransformer, "fit", side_effect=fit)):
            for trial, actual, fir, neural in session_predictions(None, 1, 2, "cpu"):
                self.assertEqual(seen[-1], [i for i in range(5) if i != trial - 1])
                np.testing.assert_array_equal(actual, targets[trial - 1])
                np.testing.assert_array_equal(fir[:, 0], blocks[TRIM + HISTORY - 1:-TRIM])
                np.testing.assert_array_equal(neural, fir)
        self.assertEqual(len(seen), 5)

    def test_released_gates_reproduce_all_trial_finger_scores_with_independent_interpolation(self):
        directory = Path(__file__).resolve().parents[1] / "results/within_subject_hybrid"
        with (directory / "scores.csv").open(newline="") as stream:
            scores = {(int(r["subject"]), int(r["session"]), int(r["test_trial"]), r["finger"]): float(r["rmse_pct_mvc"])
                      for r in csv.DictReader(stream) if r["model"] == "adaptive_hybrid"}
        with np.load(directory / "expert_predictions.npz") as data, np.load(directory / "gates.npz") as gates:
            keys = data["keys"]
            actual, fir, neural = (data[name].astype(float) for name in ("measured", "fir", "transformer"))
            knots = gates["knots"]
            self.assertEqual(len(scores), len(keys) * len(FINGERS))
            for subject, table in zip(gates["held_out_subjects"], gates["held_out_tables"], strict=True):
                test = keys[:, 0] == subject
                for f, finger in enumerate(FINGERS):
                    linear, transformer = fir[test, :, f], neural[test, :, f]
                    query = np.minimum(np.abs(np.stack((linear, transformer), axis=-1)), knots[-1])
                    w = RegularGridInterpolator((knots, knots), table[f])(query)
                    error = w * linear + (1 - w) * transformer - actual[test, :, f]
                    rmse = np.sqrt((error**2).mean(axis=1))
                    np.testing.assert_allclose(rmse, [scores[*key, finger] for key in keys[test]], atol=1e-9, rtol=0)


if __name__ == "__main__":
    unittest.main()
