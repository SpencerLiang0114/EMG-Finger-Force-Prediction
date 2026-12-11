import unittest

import numpy as np
import torch

from compare_models import histories
from compare_training_strategies import (
    HISTORY, N_WINDOWS, PHASE, all_windows, batch_histories, fold_trials, mixed_schedules, personal_samples,
    source_projection, spread_samples,
)


class TrainingStrategyTests(unittest.TestCase):
    def test_all_200_folds_only_allow_other_wearers_and_the_four_same_day_trials(self):
        keys = np.asarray([(s, d, t) for s in range(1, 21) for d in (1, 2) for t in range(1, 6)])
        for i, (s, d, t) in enumerate(keys):
            source, personal = fold_trials(keys, i)
            self.assertEqual(len(source), 190)
            self.assertEqual(set(keys[source, 0]), set(range(1, 21)) - {s})
            self.assertEqual(set(map(tuple, keys[personal])), {(s, d, j) for j in range(1, 6) if j != t})

    def test_sampling_covers_each_recording_and_matches_the_personal_training_budget(self):
        rng = np.random.default_rng(17)
        source = np.arange(190)
        local = np.array([190, 191, 193, 194])
        local_ids = personal_samples(local, rng)
        np.testing.assert_array_equal(np.sort(local_ids), np.repeat(
            (local[:, None] * N_WINDOWS + np.arange(N_WINDOWS)).ravel(), 3))
        self.assertEqual(len(local_ids), PHASE)
        for trials, budget in [(source, PHASE), (np.r_[source, local], 2 * PHASE)]:
            ids = spread_samples(trials, budget, rng)
            records, counts = np.unique(ids // N_WINDOWS, return_counts=True)
            np.testing.assert_array_equal(records, trials)
            self.assertEqual(len(np.unique(ids)), budget)
            self.assertLessEqual(np.ptp(counts), 1)

    def test_full_schedule_covers_exactly_the_permitted_windows_and_matches_staged_budget(self):
        source = np.arange(190)
        personal = np.array([190, 191, 193, 194])
        source_ids = all_windows(source)
        local_ids = personal_samples(personal, np.random.default_rng(17))
        full = mixed_schedules(source, personal, source_ids, local_ids, True)["pooled_full"]
        self.assertEqual(len(full), len(source_ids) + len(local_ids))
        unique, counts = np.unique(full, return_counts=True)
        np.testing.assert_array_equal(unique, all_windows(np.r_[source, personal]))
        self.assertEqual(counts.max(), 2)
        self.assertEqual((counts == 2).sum(), 8480)

        short_source = spread_samples(source, PHASE, np.random.default_rng(17))
        short = mixed_schedules(source, personal, short_source, local_ids, False)
        np.testing.assert_array_equal(np.sort(short["balanced_mix"]), np.sort(np.r_[short_source, local_ids]))
        self.assertEqual(len(short["pooled"]), len(short["balanced_mix"]))

    def test_target_wearers_features_do_not_change_the_source_pca(self):
        rng = np.random.default_rng(7)
        subjects = np.array([1, 1, 2, 3])
        x = rng.normal(size=(4, 224, 201)).astype(np.float32)
        a = source_projection(x, subjects, 1)
        x[:2] += 10
        b = source_projection(x, subjects, 1)
        np.testing.assert_array_equal(a[2:], b[2:])
        self.assertFalse(np.allclose(a[:2], b[:2]))

    def test_gathered_training_histories_agree_with_benchmark_including_trial_boundaries(self):
        length = N_WINDOWS + HISTORY - 1
        tokens = torch.arange(3 * length * 2).reshape(3, length, 2)
        ids = torch.tensor([0, 518, N_WINDOWS - 1, N_WINDOWS, 3 * N_WINDOWS - 1])
        observed = batch_histories(tokens, ids, torch.arange(HISTORY))
        expected = [histories(tokens[i // N_WINDOWS].numpy(), trim=0)[i % N_WINDOWS] for i in ids]
        np.testing.assert_array_equal(observed.numpy(), expected)


if __name__ == "__main__":
    unittest.main()
