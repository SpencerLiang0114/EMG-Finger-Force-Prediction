import unittest
from unittest.mock import patch

import numpy as np

from compare_models import histories, scored_histories
from cross_user_fir import BUDGETS, SCORED, calibration_target
from evaluate_context_models import METRICS, Observations, apply_profile, fit_profile, score_fit, summarize_participants
from reproduce_random import FINGERS
from train_context_models import CONTEXTS
from within_subject_ridge import RIDGE_ALPHAS, ridge_weights, score_ridge_session


class ContextExperimentTests(unittest.TestCase):
    def test_all_contexts_end_on_identical_targets_and_respect_the_label_budget(self):
        tokens = np.arange(1280)[:, None]
        raw = np.random.default_rng(2).normal(size=(2500, 5))
        np.testing.assert_array_equal(histories(tokens), scored_histories(tokens, 21))
        for context in CONTEXTS:
            windows = scored_histories(tokens, context)
            np.testing.assert_array_equal(windows[:, -1], tokens[SCORED])
            np.testing.assert_array_equal(windows[:, 0], tokens[SCORED] - context + 1)
            for seconds in BUDGETS:
                targets = calibration_target(raw, seconds, context)
                end = seconds * 2048 // 40
                self.assertEqual(len(targets), max(0, end - context + 1))
                changed = raw.copy()
                changed[seconds * 100:] = np.nan
                np.testing.assert_array_equal(calibration_target(changed, seconds, context), targets)

    def test_head_fits_an_anchored_weight_and_bias_update_without_mutating_the_base(self):
        rng = np.random.default_rng(9)
        states = rng.normal(size=(31, 64))
        sd = rng.uniform(.01, .2, 5)
        base = rng.normal(size=(31, 5)) * sd
        equal = Observations(states, base, base.copy())
        weights, bias = fit_profile("head", equal, sd, 10)
        np.testing.assert_array_equal(weights, np.zeros((64, 5)))
        np.testing.assert_array_equal(bias, np.zeros(5))

        target = base + rng.normal(size=base.shape) * sd
        prefix = Observations(states, base, target)
        design = np.column_stack((states, np.ones(len(states))))
        delta = np.linalg.lstsq(np.vstack((design, np.sqrt(10) * np.eye(65))),
                                np.vstack(((target - base) / sd, np.zeros((65, 5)))), rcond=None)[0]
        update = fit_profile("head", prefix, sd, 10)
        new = Observations(states[:3] * 2, base[:3].copy(), np.zeros((3, 5)))
        np.testing.assert_allclose(apply_profile("head", new, update, sd),
                                   new.base + (new.states @ delta[:-1] + delta[-1]) * sd)
        np.testing.assert_array_equal(prefix.base, equal.actual)

    def test_dual_ridge_matches_the_primal_solution_for_each_penalty(self):
        rng = np.random.default_rng(5)
        x, y = rng.normal(size=(21, 32)), rng.normal(size=(21, 5))
        weights = ridge_weights(x, y, RIDGE_ALPHAS).reshape(32, len(RIDGE_ALPHAS), 5)
        for i, alpha in enumerate(RIDGE_ALPHAS):
            direct = np.linalg.solve(x.T @ x + len(x) * alpha * np.eye(32), x.T @ y)
            np.testing.assert_allclose(weights[:, i], direct)

    def test_an_unusable_prefix_has_blank_scores_and_an_independent_zero_shot_control(self):
        rng = np.random.default_rng(10)
        trial = Observations(rng.normal(size=(20, 4)), rng.normal(size=(20, 5)), rng.normal(size=(20, 5)))
        empty = Observations(*(a[:0] for a in trial))
        prefixes = {s: empty if s == 1 else trial for s in BUDGETS}
        data = {15: (prefixes, {2: trial})}
        targets = {15: (np.ones((2, 5)), {2: 100 * trial.actual})}
        rows = list(score_fit(data, targets, np.ones(5), {"affine": 10, "head": 10}, {}))
        unavailable = [r for r in rows if r["calibration_s"] == 1]
        self.assertEqual(len(unavailable), 10)
        self.assertTrue(all(not r["available"] and r["calibration_windows"] == 0 and r["rmse_v"] == ""
                            for r in unavailable))
        zero = [r for r in rows if r["calibration"] == "zero"]
        np.testing.assert_allclose([r["rmse_v"] for r in zero],
                                   np.sqrt(np.mean((trial.base - trial.actual)**2, axis=0)))

    def test_calibration_reduction_averages_the_individual_participants_ratios(self):
        rows = []
        for subject, base, calibrated in ((18, 1, .5), (19, 10, 15)):
            for method, seconds, value in (("zero", 0, base), ("affine", 5, calibrated)):
                rows.append(dict(split="test", model="mamba", context=21, subject=subject, calibration=method,
                                 calibration_s=seconds, calibration_windows=236 if seconds else 0,
                                 available=True, **dict.fromkeys(METRICS, value)))
        report = [r for r in summarize_participants(rows) if r["calibration"] == "affine"]
        self.assertEqual([r["mvc_rmse_reduction_pct"] for r in report], [50., -50., 0.])

    def test_outer_ridge_penalty_uses_only_the_other_four_trials(self):
        targets = [np.arange(4)[:, None] + np.full((4, len(FINGERS)), t) for t in range(5)]
        inner, outer = [], []

        def predictions(features, observed, train, held_out, alphas, *, intercept=False):
            self.assertEqual(intercept, fit_intercept)
            for valid in held_out:
                self.assertNotIn(valid, train)
                if len(train) == 3:
                    excluded, = set(range(5)).difference([*train, valid])
                    inner.append((excluded, valid))
                    # Each outer fold has a different known best penalty.
                    errors = np.abs(np.arange(len(alphas)) - excluded)
                    yield valid, observed[valid][:, None, :] + errors[None, :, None]
                else:
                    outer.append((valid, list(train), list(alphas)))
                    yield valid, observed[valid][:, None, :]

        for fit_intercept in (False, True):
            inner.clear()
            outer.clear()
            with patch("within_subject_ridge.trial_predictions", side_effect=predictions):
                rows = list(score_ridge_session(list(range(5)), targets, 1, 1, intercept=fit_intercept))
            self.assertEqual(set(inner), {(a, b) for a in range(5) for b in range(5) if a != b})
            self.assertEqual(outer, [(i, [j for j in range(5) if j != i], [RIDGE_ALPHAS[i]]) for i in range(5)])
            self.assertTrue(all(row["rmse_pct_mvc"] == 0 for row in rows))


if __name__ == "__main__":
    unittest.main()
