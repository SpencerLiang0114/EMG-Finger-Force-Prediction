import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from cross_user_fir import SCORED, TRAIN, calibration_target
from reproduce_random import EMG_HZ, FORCE_HZ, HISTORY, WINDOW, windowed_force
from train_calibration_head import (
    CALIBRATION_SECONDS, HEAD_FILE, HEAD_PENALTY, SEED, fit_shared_head, load_calibration_head,
)
from train_context_models import MODEL_DIR, load_model


class CalibrationHeadTests(unittest.TestCase):
    def test_saved_head_loads_on_its_original_encoder(self):
        directory = Path(__file__).resolve().parents[1] / MODEL_DIR
        original, epoch, _ = load_model(directory, "mamba", HISTORY, SEED, "cpu")
        learned = load_calibration_head(directory)
        saved = torch.load(directory / HEAD_FILE, map_location="cpu", weights_only=True)
        self.assertEqual((saved["subjects"], saved["base_epoch"], saved["calibration_s"], saved["head_penalty"]),
                         (list(TRAIN), epoch, CALIBRATION_SECONDS, HEAD_PENALTY))
        expected = original.state_dict()
        expected["head.1.weight"] = saved["weights"]["weight"]
        expected["head.1.bias"] = saved["weights"]["bias"]
        for name, weight in learned.state_dict().items():
            torch.testing.assert_close(weight, expected[name], rtol=0, atol=0)
        self.assertFalse(torch.equal(original.head[1].weight, learned.head[1].weight))

    def test_shared_head_minimizes_cross_trial_calibration_loss(self):
        rng = np.random.default_rng(4)
        torch.manual_seed(4)
        subjects = (1, 2)
        layer = torch.nn.Linear(3, 5)
        model = SimpleNamespace(input_projection=layer, head=(None, layer), encode=lambda history: history[:, -1])
        mean, sd = np.linspace(-0.1, 0.1, 5), np.linspace(0.1, 0.5, 5)
        pca = np.zeros(3), np.ones(3), np.eye(3)
        records = {(s, t): (rng.normal(size=(10 * EMG_HZ // WINDOW, 3)).astype(np.float32),
                             rng.normal(loc=s * t / 8, size=(10 * FORCE_HZ, 5)))
                   for s in subjects for t in range(1, 6)}
        with (
            patch("train_calibration_head.TRAIN", subjects),
            patch("compare_models.read_trial", side_effect=lambda root, s, t: records[s, t]),
        ):
            fit = fit_shared_head(None, model, pca, mean, sd)

        initial = torch.vstack((layer.weight.T, layer.bias)).detach().double()
        shared = torch.vstack((fit["weight"].T, fit["bias"])).double().requires_grad_()
        loss = (shared - initial).square().sum()
        n_targets = 0
        for subject in subjects:
            trials = []
            for t in range(1, 6):
                x, force = records[subject, t]
                design = torch.from_numpy(np.column_stack((x, np.ones(len(x)))))
                support = design[HISTORY - 1:CALIBRATION_SECONDS * EMG_HZ // WINDOW]
                labels = torch.from_numpy((calibration_target(force, CALIBRATION_SECONDS) - mean) / sd)
                target = torch.from_numpy((windowed_force(force)[SCORED] - mean) / sd)
                trials.append((support, labels, design[SCORED], target))

            for i, (support, labels, _, _) in enumerate(trials):
                # Fit an absolute head around the candidate; autograd differentiates through
                # this solve independently of the trainer's accumulated normal equations.
                normal = support.T @ support + HEAD_PENALTY * torch.eye(len(shared), dtype=shared.dtype)
                adapted = torch.linalg.solve(normal, support.T @ labels + HEAD_PENALTY * shared)
                for j, (_, _, inputs, target) in enumerate(trials):
                    if i != j:
                        base_error = (inputs @ shared - target).square().sum()
                        adapted_error = (inputs @ adapted - target).square().sum()
                        loss = loss + base_error + adapted_error
                        n_targets += 2 * len(target)

        gradient, = torch.autograd.grad(loss / n_targets, shared)
        self.assertGreater((shared - initial).abs().max().item(), 0.01)
        self.assertLess(gradient.abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
