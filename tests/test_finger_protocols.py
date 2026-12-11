import unittest

import numpy as np
import pandas as pd
import torch

from evaluate_finger_models import FAMILIES, SEEDS, train_encoders
from evaluate_finger_protocols import OUTPUT, directional_profile
from evaluate_sparse_calibration import fit_pairs
from force_signal import FINGERS
from sparse_calibration import CalibrationModel
from wearable_experiments import RESULTS


class FingerProtocolTests(unittest.TestCase):
    def test_single_sensor_reads_only_its_column_and_preserves_other_heads(self):
        model = CalibrationModel.load(RESULTS / "directional_calibration/calibrator.npz")
        rng = np.random.default_rng(3)
        x = model.base.mean + rng.normal(size=(22, len(model.base.mean))) * model.base.scale
        y = rng.normal(size=(22, len(FINGERS)))
        expected = fit_pairs(model, (x, y)).predict(x)
        for f in range(len(FINGERS)):
            masked = np.full_like(y, np.nan)
            masked[:, f] = y[:, f]
            supports = [(x, masked) if i == f else None for i in range(len(FINGERS))]
            actual = directional_profile(model, supports).predict(x)
            np.testing.assert_allclose(actual[:, f], expected[:, f], atol=1e-12)
            others = np.arange(len(FINGERS)) != f
            np.testing.assert_allclose(actual[:, others], model.base.predict(x)[:, others], atol=1e-12)

    def test_independent_training_cannot_use_other_fingers_labels(self):
        generator = torch.Generator().manual_seed(42)
        x = torch.randn(50, 4, generator=generator)
        y = torch.randn(50, 5, generator=generator)
        a = train_encoders(x, y, 5, 7, 17)
        changed = y.clone()
        changed[:, 0] *= -1
        b = train_encoders(x, changed, 5, 7, 17)
        for f in range(1, 5):
            torch.testing.assert_close(a[f](x), b[f](x), rtol=0, atol=0)
        self.assertFalse(torch.equal(a[0](x), b[0](x)))

    def test_controls_match_the_previous_trials_and_every_seed_is_scored(self):
        index = ["subject", "session", "trial", "finger"]
        scores = pd.read_csv(OUTPUT / "protocol_scores.csv", dtype={"trial": str})
        self.assertFalse(scores.duplicated(["arm", "endpoint", *index]).any())
        old = pd.read_csv(RESULTS / "guided_calibration/scores.csv", dtype={"test_trial": str})
        old = old.rename(columns={"test_trial": "trial"}).query("calibration_s == 25")
        for old_arm, new_arm in (("random", "random25"), ("all_together", "synchronous25")):
            expected = old[old.arm == old_arm].set_index(index).sort_index().rmse_pct_mvc
            actual = scores[(scores.arm == new_arm) & (scores.endpoint == "random")].set_index(index).sort_index().rmse_pct_mvc
            self.assertEqual(len(actual), 800)
            self.assertTrue(actual.index.equals(expected.index))
            np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
        neural = pd.read_csv(OUTPUT / "model_scores.csv")
        keys = ["model", "seed", "arm", "subject", "session"]
        self.assertFalse(neural.duplicated([*keys, "endpoint", "trial", "finger"]).any())
        sizes = neural.groupby(keys + ["endpoint"]).size().unstack()
        self.assertEqual(len(sizes), len(FAMILIES) * len(SEEDS) * 4 * 40)
        self.assertTrue((sizes[["random", "isolated_active", "isolated_other"]] == [20, 5, 20]).all().all())
        budgets = pd.read_csv(OUTPUT / "budgets.csv")
        for arm, count in {"random25": 610, "serial_target125": 610, "random_split25": 550,
                           "serial_all25": 550, "serial_target25": 110, "mixed25": 535}.items():
            matched = budgets[budgets.arm == arm]
            self.assertEqual(len(matched), 40)
            np.testing.assert_array_equal(matched.usable_scalar_labels, np.full(40, count))


if __name__ == "__main__":
    unittest.main()
