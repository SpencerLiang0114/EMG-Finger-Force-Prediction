import unittest
from functools import partial

import numpy as np
import torch

from compare_models import held_out_predictions, histories, linear_prediction, project
from cross_user_fir import calibration_target
from reproduce_random import EMG_HZ, FINGERS, FORCE_HZ, HISTORY, TRIM, WINDOW, design_matrix
from sequence_models import SEQUENCE_MODELS, ForceRegressor, predict_volts


class ModelComparisonTests(unittest.TestCase):
    def test_chronological_histories_match_the_published_fir_inputs(self):
        rng = np.random.default_rng(3)
        emg = rng.normal(size=(2 * TRIM + HISTORY + 17, 5))
        pca = (rng.normal(size=5), rng.uniform(0.2, 2, size=5), rng.normal(size=(5, 3)))
        tokens, _ = project({(1, 2): (emg, None)}, pca)[1, 2]
        sequences = histories(tokens)
        np.testing.assert_array_equal(sequences[0], tokens[TRIM:TRIM + HISTORY])
        np.testing.assert_array_equal(sequences[-1, -1], tokens[-TRIM - 1])
        weights = rng.normal(size=(HISTORY, 3, len(FINGERS)))
        fir_weights = weights[::-1].swapaxes(0, 1).reshape(-1, len(FINGERS))
        expected = design_matrix(emg, *pca) @ fir_weights
        np.testing.assert_allclose(linear_prediction(weights.reshape(-1, len(FINGERS)), sequences), expected)

    def test_neural_calibration_matches_processing_only_the_available_prefix(self):
        rng = np.random.default_rng(4)
        end = EMG_HZ // WINDOW
        tokens = rng.normal(size=(end + 9, 6))
        force = rng.normal(size=(FORCE_HZ + 10, len(FINGERS)))
        target = calibration_target(force, 1)
        for name in SEQUENCE_MODELS:
            with self.subTest(name=name):
                torch.manual_seed(4)
                model = ForceRegressor(name, tokens.shape[1]).eval()
                predict = partial(predict_volts, model, np.zeros(5), np.ones(5))
                expected = predict(histories(tokens[:end], trim=0))
                altered = tokens.copy()
                altered[end:] += 100
                inputs = {15: (histories(altered, trim=0), {1: target}, {})}
                prefixes, _ = held_out_predictions(inputs, predict)[15]
                predicted, actual = prefixes[1]
                self.assertEqual(predicted.shape, (31, len(FINGERS)))
                np.testing.assert_allclose(predicted, expected, rtol=1e-5, atol=1e-6)
                np.testing.assert_array_equal(actual, target)

    def test_temporal_convolutions_are_causal_and_cover_all_21_blocks(self):
        torch.manual_seed(17)
        encoder = ForceRegressor("cnn", 3).encoder.eval()
        tokens = torch.randn(2, HISTORY, 64, requires_grad=True)
        encoded = encoder(tokens)
        prefix = 9
        torch.testing.assert_close(encoded[:, :prefix], encoder(tokens[:, :prefix]))
        gradient, = torch.autograd.grad(encoded[0, -1].sum(), tokens)
        self.assertTrue((gradient[0].abs().sum(dim=1) > 0).all())
        self.assertEqual(gradient[1].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
