import unittest

import numpy as np

from evaluate_blend_weights import evaluate, fit_weights


class BlendWeightTests(unittest.TestCase):
    def test_recovers_finger_weights_including_zero_and_one(self):
        rng = np.random.default_rng(17)
        ridge, neural = rng.normal(size=(2, 8, 40, 5))
        expected = np.array([0, .25, .5, .75, 1])
        measured = (1 - expected) * ridge + expected * neural
        np.testing.assert_allclose(fit_weights(ridge, neural, measured)["learned_finger"], expected, atol=1e-5)
        measured = .7 * ridge + .3 * neural
        np.testing.assert_allclose(fit_weights(ridge, neural, measured)["learned_shared"], .3, atol=1e-5)
        np.testing.assert_array_equal(fit_weights(ridge, ridge, measured)["learned_finger"], .5)

    def test_wearers_own_targets_and_test_predictions_do_not_change_their_weights(self):
        rng = np.random.default_rng(17)
        keys = np.array([(s, 1, t) for s in range(1, 6) for t in range(1, 3)])
        measured, ridge, neural, validation = rng.normal(size=(4, len(keys), 12, 5))
        _, before = evaluate(keys, measured, ridge, neural, validation)
        for array in (measured, ridge, neural, validation):
            array[keys[:, 0] == 1] += 100.
        _, after = evaluate(keys, measured, ridge, neural, validation)
        self.assertEqual([r for r in before if r["subject"] == 1], [r for r in after if r["subject"] == 1])
        self.assertEqual(before[0]["validation_wearers"], "2 3 4 5")
