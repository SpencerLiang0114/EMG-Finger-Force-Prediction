import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy import signal

from cross_user_fir import SCORED
from evaluate_wearable import Trial, grouped_folds, score_person
from predict_wearable import stream_trial
from reproduce_random import EMG_HZ, FINGERS, FORCE_HZ, HISTORY, WINDOW, read_volts, windowed_force
from wearable_decoder import (DENSE_ELECTRODES, ELECTRODES, INITIAL_STATE, SOS, EMGStream,
                              ForceDecoder, prefix_pairs, read_emg)


ROOT = Path(__file__).resolve().parents[1]


class WearableTests(unittest.TestCase):
    def test_irregular_packets_match_independent_batch_filter_and_lag_bins(self):
        raw = np.random.default_rng(4).normal(size=(2593, 2)) + [30, -20]
        filtered, _ = signal.sosfilt(SOS, raw, axis=0, zi=INITIAL_STATE[:, :, None] * raw[0])
        complete = len(raw) // WINDOW * WINDOW
        rms = np.sqrt(np.mean(filtered[:complete].reshape(-1, WINDOW, 2)**2, axis=1))
        expected = [np.concatenate((rms[t-3:t].mean(0), rms[t-9:t-3].mean(0), rms[t-21:t-9].mean(0)))
                    for t in range(HISTORY, len(rms) + 1)]
        stream = EMGStream(2)
        cuts = [0, 1, 17, 40, 839, 840, 843, 844, 1001, 2400, len(raw)]
        parts = [stream.push(raw[a:b], a) for a, b in zip(cuts, cuts[1:])]
        np.testing.assert_array_equal(np.concatenate([ends for ends, _ in parts]),
                                      np.arange(HISTORY * WINDOW, complete + 1, WINDOW))
        np.testing.assert_allclose(np.concatenate([x for _, x in parts]), expected, atol=1e-13)

    def test_gap_restarts_filter_partial_window_and_warmup_at_new_sample_index(self):
        raw = np.random.default_rng(5).normal(size=(3000, 3))
        stream = EMGStream(3)
        stream.push(raw[:903], 0)
        start = 1017
        end, _ = stream.push(raw[start:start + 839], start)
        self.assertEqual(len(end), 0)
        ends, x = stream.push(raw[start + 839:], start + 839)
        expected_ends, expected = EMGStream(3).push(raw[start:], start)
        self.assertEqual(ends[0], start + HISTORY * WINDOW)
        np.testing.assert_array_equal(ends, expected_ends)
        np.testing.assert_allclose(x, expected)

    def test_rejected_packets_do_not_advance_or_contaminate_stream(self):
        raw = np.random.default_rng(2).normal(size=(1537, 2))
        stream = EMGStream(2)
        stream.push(raw[:600], 0)
        for packet, start in ((raw[:10], 500), (np.full((40, 2), np.nan), 600), (raw[:10, :1], 600)):
            with self.assertRaises(ValueError):
                stream.push(packet, start)
        ends, x = stream.push(raw[600:], 600)
        expected_ends, expected = EMGStream(2).push(raw, 0)
        np.testing.assert_array_equal(ends, expected_ends)
        np.testing.assert_allclose(x, expected)

    def test_calibration_has_no_access_to_future_emg_or_labels(self):
        rng = np.random.default_rng(17)
        samples = rng.normal(size=(6 * EMG_HZ, 2))
        force = rng.normal(size=(6 * FORCE_HZ, len(FINGERS)))
        _, full = EMGStream(2).push(samples, 0)
        x, y = prefix_pairs(full, force, 5)
        samples[5 * EMG_HZ:] += 100
        force[5 * FORCE_HZ:] = np.nan
        _, changed = EMGStream(2).push(samples, 0)
        other_x, other_y = prefix_pairs(changed, force, 5)
        self.assertEqual(x.shape, (236, 6))
        np.testing.assert_array_equal(x, other_x)
        np.testing.assert_array_equal(y, other_y)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            prefix_pairs(x[:-1], force, 5)

    def test_calibration_matches_augmented_least_squares_and_profile_round_trip(self):
        rng = np.random.default_rng(12)
        x, y = rng.normal(size=(80, 6)), rng.normal(size=(80, len(FINGERS)))
        model = ForceDecoder(("ED-3-3", "FP-6-6"), x.mean(0), x.std(0), rng.normal(size=(6, 5)),
                             rng.normal(size=5), 10)
        before = model.predict(x)
        fit = model.calibrated(x, y)
        design = np.column_stack(((x - model.mean) / model.scale, np.ones(len(x))))
        delta = np.linalg.lstsq(np.vstack((design, np.sqrt(10) * np.eye(7))),
                                np.vstack((y - before, np.zeros((7, 5)))), rcond=None)[0]
        np.testing.assert_allclose(fit.predict(x), before + design @ delta)
        np.testing.assert_array_equal(before, model.predict(x))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.npz"
            fit.save(path)
            loaded = ForceDecoder.load(path)
            self.assertEqual(loaded.electrodes, model.electrodes)
            np.testing.assert_array_equal(loaded.predict(x), fit.predict(x))

    def test_outer_folds_hold_out_each_entire_person_once(self):
        scored = []
        for train, validation, test in grouped_folds():
            self.assertEqual((len(train), len(validation), len(test)), (12, 4, 4))
            self.assertEqual(len(set(train + validation + test)), 20)
            scored.extend(test)
        self.assertEqual(sorted(scored), list(range(1, 21)))

    def test_next_day_labels_can_change_fresh_profiles_but_cannot_change_carried_profile(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(1260, 6))
        y = rng.normal(size=(2500, 5))
        trial = Trial(x, y, windowed_force(y)[SCORED])
        day_one = [trial] * 5
        model = ForceDecoder(("ED-3-3", "FP-6-6"), np.zeros(6), np.ones(6), np.zeros((6, 5)),
                             np.zeros(5), 100)

        def scores(offset):
            changed = trial._replace(force=y + offset)
            with patch("evaluate_wearable.mvc_scales", return_value=np.ones((2, 5))):
                rows = score_person(ROOT, 20, (day_one, [changed, *day_one[1:]]), model)
                return {(r["method"], r["finger"]): r["rmse_v"] for r in rows if
                        r["session"] == 2 and r["test_trial"] == 2 and r["calibration_s"] == 25}

        a, b = scores(0), scores(1)
        for f in FINGERS:
            self.assertEqual(a["carry", f], b["carry", f])
            self.assertGreater(b["fresh", f], a["fresh", f])

    def test_shipped_trace_reproduces_held_out_trial_scores_for_every_finger(self):
        results = ROOT / "results/wearable"
        with (results / "example.csv").open() as stream:
            trace = list(csv.DictReader(stream))
        with (results / "scores.csv").open() as stream:
            scores = [r for r in csv.DictReader(stream) if
                      (r["protocol"], r["channels"], r["subject"], r["session"], r["test_trial"])
                      == ("reference", "16", "18", "1", "2")]
        model = ForceDecoder.load(results / "decoder.npz")
        self.assertEqual(model.electrodes, ELECTRODES)
        self.assertEqual(ForceDecoder.load(results / "decoder_256.npz").electrodes, DENSE_ELECTRODES)
        for finger in FINGERS:
            rows = [r for r in trace if r["finger"] == finger]
            np.testing.assert_array_equal([float(r["time_s"]) for r in rows],
                                          (np.arange(1280)[SCORED] + 1) * WINDOW / EMG_HZ)
            for output, method, seconds in (("population", "population", "0"), ("calibrated", "fresh", "25"),
                                            ("calibrated", "time_shift", "25")):
                record, = (r for r in scores if (r["finger"], r["method"], r["calibration_s"]) ==
                           (finger, method, seconds))
                for unit in ("v", "pct_mvc"):
                    estimate = np.array([float(r[f"{output}_{unit}"]) for r in rows])
                    if method == "time_shift":
                        estimate = np.roll(estimate, len(rows) // 2)
                    error = estimate - [float(r[f"measured_{unit}"]) for r in rows]
                    self.assertAlmostEqual(np.sqrt(np.mean(error**2)), float(record[f"rmse_{unit}"]), places=9)
                    self.assertAlmostEqual(np.mean(np.abs(error)), float(record[f"mae_{unit}"]), places=9)

    def test_recorded_raw_packets_match_named_channels_and_saved_predictions(self):
        directory = ROOT / "data/hyser/2.0.0/random_dataset/subject18_session1"
        if not (directory / "random_raw_sample2.dat").exists():
            self.skipTest("Run the --example download for the raw-record integration check")
        model = ForceDecoder.load(ROOT / "results/wearable/decoder.npz")
        raw = read_emg(directory, 2)
        dense = read_emg(directory, 2, DENSE_ELECTRODES, stop=100)
        np.testing.assert_array_equal(raw[:100], dense[:, [DENSE_ELECTRODES.index(e) for e in ELECTRODES]])
        support = read_emg(directory, 1)
        labels = read_volts(directory / "random_force_sample1", FORCE_HZ, len(FINGERS))
        _, support_x = EMGStream().push(support, 0)
        profile = model.calibrated(*prefix_pairs(support_x, labels, 25))
        ends, before, after = stream_trial(raw, model, profile)
        with (ROOT / "results/wearable/example.csv").open() as stream:
            trace = list(csv.DictReader(stream))
        for col, values in (("population_v", before), ("calibrated_v", after)):
            expected = np.array([float(r[col]) for r in trace]).reshape(-1, len(FINGERS))
            mask = np.isin(ends, (np.arange(1280)[SCORED] + 1) * WINDOW)
            np.testing.assert_allclose(values[mask], expected, rtol=1e-9, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
