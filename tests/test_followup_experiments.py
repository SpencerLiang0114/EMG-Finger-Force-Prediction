import csv
import unittest
from unittest.mock import patch

import numpy as np
from scipy import signal
import torch

from evaluate_wearable import Trial
from evaluate_wearable_faults import SHIFTED, disconnect
from evaluate_wearable_temporal import TemporalConv, conv_features
from force_events import force_response
from force_signal import EMG_HZ, FINGERS, HISTORY, WINDOW
from wearable_decoder import ELECTRODES, EMGStream, INITIAL_STATE, SOS, pool_histories
from wearable_experiments import RESULTS
from within_subject_ridge import trial_predictions


class FollowupTests(unittest.TestCase):
    def test_intercept_matches_unpenalized_primal_for_each_inner_penalty(self):
        rng = np.random.default_rng(9)
        x = [rng.normal(size=(15, 4)) + i for i in range(5)]
        y = [rng.normal(size=(15, 5)) + 10 * i for i in range(5)]
        train, valid, alphas = (0, 2, 4), (1, 3), (0.1, 10)
        design = np.column_stack((np.concatenate([x[i] for i in train]), np.ones(45)))
        target = np.concatenate([y[i] for i in train])
        with (patch("within_subject_ridge.pca_from_training", return_value=()),
              patch("within_subject_ridge.design_matrix", side_effect=lambda a: a.copy())):
            for i, pred in trial_predictions(x, y, train, valid, alphas, intercept=True):
                for j, alpha in enumerate(alphas):
                    penalty = np.diag([len(design) * alpha] * 4 + [0])
                    weights = np.linalg.solve(design.T @ design + penalty, design.T @ target)
                    np.testing.assert_allclose(pred[:, j], x[i] @ weights[:-1] + weights[-1], atol=1e-10)

    def test_packet_histories_have_the_same_order_and_rms_as_an_independent_filter(self):
        raw = np.random.default_rng(3).normal(size=(63 * WINDOW + 7, len(ELECTRODES)))
        filtered, _ = signal.sosfilt(SOS, raw, axis=0, zi=INITIAL_STATE[:, :, None] * raw[0])
        rms = np.sqrt((filtered[:63 * WINDOW].reshape(63, WINDOW, -1)**2).mean(axis=1))
        expected = np.stack([rms[i:i + HISTORY] for i in range(len(rms) - HISTORY + 1)])
        stream = EMGStream()
        ends, histories = [], []
        for start in range(0, len(raw), 71):
            at, x = stream.push_histories(raw[start:start + 71], start)
            ends.extend(at)
            histories.extend(x)
        np.testing.assert_array_equal(ends, np.arange(HISTORY, 64) * WINDOW)
        np.testing.assert_allclose(histories, expected, rtol=1e-12)
        expected_bins = np.column_stack([expected[:, a:b].mean(axis=1) for a, b in ((18, 21), (12, 18), (0, 12))])
        np.testing.assert_allclose(pool_histories(np.array(histories)), expected_bins)
        # A packet gap starts a new filter and requires another 21 complete blocks.
        at, _ = stream.push_histories(raw[:(HISTORY - 1) * WINDOW], len(raw) + 1)
        self.assertEqual(len(at), 0)

    def test_disconnected_site_matches_a_flat_raw_channel(self):
        raw = np.random.default_rng(4).normal(size=(40 * WINDOW, len(ELECTRODES)))
        _, features = EMGStream().push(raw, 0)
        trial = Trial(features, None, None)
        for i in (0, 7, 15):
            flat = raw.copy()
            flat[:, i] = 0
            _, expected = EMGStream().push(flat, 0)
            np.testing.assert_allclose(disconnect(trial, i).features, expected)
        for name, neighbor in zip(ELECTRODES, SHIFTED, strict=True):
            grid, row, col = name.split("-")
            self.assertEqual(neighbor, f"{grid}-{row}-{int(col) + 1}")

    def test_convolution_reads_the_intended_site_and_block(self):
        rng = np.random.default_rng(11)
        sites = len(ELECTRODES)
        x = rng.uniform(size=(6, HISTORY, sites)).astype(np.float32)
        positions = (0, 10, HISTORY - 1)
        encoder = TemporalConv(np.zeros(sites), np.ones(sites))
        with torch.no_grad():
            encoder.conv.weight.zero_()
            encoder.conv.bias.zero_()
            for band, t in enumerate(positions):
                encoder.conv.weight[band::3, 0, t] = 1
        expected = torch.nn.functional.gelu(torch.from_numpy(x[:, positions, :].reshape(len(x), -1))).numpy()
        np.testing.assert_allclose(conv_features(encoder, x), expected, atol=1e-6)
        per_window = np.concatenate([conv_features(encoder, window[None]) for window in x])
        np.testing.assert_allclose(per_window, expected, atol=1e-6)

    def test_force_metrics_count_misses_and_signed_delays(self):
        y, p = np.zeros(100), np.zeros(100)
        y[15:25], y[40:50], y[65:75] = 10, -12, 8
        p[17:25], p[38:50], p[66:75] = 7, -14, -8
        m = force_response(y, p)
        self.assertEqual((m["onsets"], m["detected_onsets"], m["rest_windows"]), (3, 2, 70))
        self.assertEqual(m["delay_sum_ms"], 0)
        self.assertEqual(m["peak_attenuation_sum_pct_mvc"], 3 - 2 + 8)
        self.assertEqual(m["rest_abs_sum_pct_mvc"], 28)
        p[38:50] = 0
        self.assertEqual(force_response(y, p)["delay_sum_ms"], 2 * WINDOW / EMG_HZ * 1000)

    def test_clean_controls_reproduce_all_grouped_scores(self):
        def key(r):
            return tuple(r[k] for k in ("subject", "session", "test_trial", "finger", "calibration_s"))

        with (RESULTS / "directional_calibration/scores.csv").open() as stream:
            truth = {key(r): [float(r["rmse_pct_mvc"]), float(r["rmse_v"])] for r in csv.DictReader(stream)
                     if r["protocol"] == "grouped" and r["method"] in ("directional_population", "prior_floor")}
        for path, column, arm in (("guided_calibration", "arm", "random"), ("wearable_temporal", "model", "three_bins")):
            with (RESULTS / path / "scores.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r[column] == arm]
            expected = {k for k in truth if path == "wearable_temporal" or k[-1] != "0"}
            self.assertEqual({key(r) for r in rows}, expected)
            self.assertEqual(len(rows), len(expected))
            np.testing.assert_allclose([[float(r["rmse_pct_mvc"]), float(r["rmse_v"])] for r in rows],
                                       [truth[key(r)] for r in rows], rtol=0, atol=1e-9)
            for r in rows:
                window = int(r["calibration_s"])
                self.assertEqual((int(r["test_windows"]), int(r["force_readings"]), int(r["fitted_pairs"])),
                                 (1060, window * 5, {0: 0, 5: 22, 25: 122}[window]))
        with (RESULTS / "wearable_faults/regressions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 20 * 2 * len(FINGERS) * 2)
        for r in rows:
            for phase, budget in (("before", "0"), ("after", r["calibration_s"])):
                scores = [truth[r["subject"], r["session"], str(t), r["finger"], budget] for t in range(2, 6)]
                np.testing.assert_allclose(np.mean(scores, axis=0), [float(r[f"{phase}_pct_mvc"]),
                                           float(r[f"{phase}_mv"]) / 1000], rtol=0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
