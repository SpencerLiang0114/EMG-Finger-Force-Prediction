import csv
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from force_signal import EMG_HZ, FINGERS
from replay_calibration import CALIBRATION, DIRECTIONAL, RESULTS, app, cohort, example, paper_results
from replay_calibration import DENSE, DENSE_METHODS, dense_results, wearable_model_scores
from replay_model import fit_profiles
from reproduce_random import percent_mvc
from wearable_decoder import ELECTRODES, EMGStream, read_emg


def reference_scores(day):
    scores = {}
    for filename in ("scores.csv", "replay_scores.csv"):
        with (DIRECTIONAL / filename).open() as stream:
            for r in csv.DictReader(stream):
                if (r["protocol"], r["subject"], r["session"], r["test_trial"]) == ("reference", "20", str(day), "5"):
                    scores[r.get("method", "replay"), int(r["calibration_s"]), r["finger"]] = r
    return scores


class ReplayAppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.labels = (DIRECTIONAL / "subject20_s1_t1_5hz.csv").read_text()

    def test_preprocessing_excerpt_covers_the_same_scored_history(self):
        excerpt = json.loads((RESULTS / "preprocessing_example.json").read_text())
        start = excerpt["start_s"]
        n = len(excerpt["emg"]["raw"])
        self.assertEqual((n, len(excerpt["emg"]["preprocess"])), (840, 840))
        end = start + n / excerpt["emg_hz"]
        force = excerpt["force"]
        self.assertEqual(len(force["raw"]), int(np.ceil(end * excerpt["force_hz"])) - start * excerpt["force_hz"])
        blocks = np.array(force["preprocess"]).reshape(21, 40).mean(axis=1)
        with np.load(RESULTS / "within_subject_replay.npz") as recording:
            for key in ("subject", "session", "trial"):
                self.assertEqual(excerpt[key], int(recording[key]))
            scored = (recording["time_s"] > start) & (recording["time_s"] <= end)
            targets = recording["measured"][scored, FINGERS.index(excerpt["finger"])]
            np.testing.assert_allclose(blocks, targets, atol=5.1e-7, rtol=0)

    def test_featured_replay_matches_all_three_scored_models(self):
        paper = paper_results()
        trace = paper["trace"]
        self.assertEqual(paper["recording"], {"subject": 2, "session": 1, "trial": 4})
        self.assertEqual(paper["example_finger"], "index")
        measured = np.array(trace["measured"]).T
        with np.load(RESULTS / "within_subject_replay.npz") as data:
            np.testing.assert_array_equal(trace["time"], data["time_s"])
            np.testing.assert_allclose(measured, data["measured"], rtol=0, atol=5.1e-6)
        with (RESULTS / "directional_transfer/within_scores.csv").open() as stream:
            scores = {(r["model"], r["finger"]): float(r["rmse_pct_mvc"]) for r in csv.DictReader(stream)
                      if (r["subject"], r["session"], r["test_trial"]) == ("2", "1", "4")}
        for key, name in (("directional", "directional"), ("transformer", "transfer_transformer"), ("hybrid", "transfer_blend")):
            expected = [scores[name, f] for f in FINGERS]
            actual = np.sqrt(np.mean((np.array(trace[key]).T - measured)**2, axis=0))
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
            np.testing.assert_allclose(trace["rmse"][key], expected, rtol=0, atol=1e-5)
        self.assertEqual(paper["comparison"][0][0], "Pretrained Transformer + directional ridge · 50/50")
        self.assertEqual(round(paper["blend"], 4), 6.3577)
        self.assertEqual(round(paper["previous"], 4), 6.6184)
        self.assertEqual((paper["improved"], paper["participants"], paper["trials"]), (20, 20, 200))
        np.testing.assert_allclose(paper["interval"], [0.1930, 0.3307], atol=1e-4)

    def test_dense_replay_matches_each_held_out_trial_finger_score_and_selected_method(self):
        trace = self.client.get("/dense-calibration.json").get_json()
        self.assertEqual(len(trace["time"]), 1060)
        with (RESULTS / "directional_transfer/calibration_scores.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["subject"] == "20" and r["test_trial"] == "5"]
        self.assertEqual(len(rows), 3 * 11 * 5)
        for r in rows:
            prefix = r["protocol"] + "_" + r["session"]
            key = prefix + "_" + r["calibration_s"] + "_"
            f = FINGERS.index(r["finger"])
            error = np.array(trace[key + r["method"]][f]) - trace[prefix + "_measured"][f]
            self.assertAlmostEqual(np.sqrt(np.mean(error**2)), float(r["rmse_pct_mvc"]), places=5)
            if r["calibration_s"] != "0" and r["selected"] == "1":
                self.assertEqual(trace[key + "method"], r["method"])

    def test_dense_wearer_reductions_match_published_frozen_comparisons(self):
        scores, effects = dense_results()
        with (DENSE / "paired.csv").open() as stream:
            pairs = [r for r in csv.DictReader(stream) if r["reference"] == "frozen"]
        self.assertEqual(len(pairs), 3 * 2 * len(DENSE_METHODS))
        for row in pairs:
            group = row["protocol"] + "_" + row["session"]
            budget, method = row["calibration_s"], row["method"]
            result = effects[group][budget][method]
            before, after = np.array(result["scores"]).T
            self.assertEqual(len(before), 20)
            np.testing.assert_allclose(result["wearers"], before - after)
            self.assertAlmostEqual(before.mean(), scores[group]["0"]["frozen"])
            self.assertAlmostEqual(after.mean(), scores[group][budget][method])
            self.assertEqual(result["improved"], int(row["improved"]))
            np.testing.assert_allclose([result["reduction"], *result["interval"]],
                                       [-float(row[k]) for k in ("delta_points", "ci_high", "ci_low")])

    def test_inspector_uses_rectified_heads_and_equal_branch_weights_at_every_frame(self):
        paper = paper_results()
        trace = {k: np.asarray(v) for k, v in paper["trace"].items() if k != "rmse"}
        self.assertTrue(np.all(trace["extension"] >= 0) and np.all(trace["flexion"] >= 0))
        np.testing.assert_allclose(trace["extension"] - trace["flexion"], trace["directional"], atol=1.5e-5, rtol=0)
        np.testing.assert_allclose((trace["directional"] + trace["transformer"]) / 2, trace["hybrid"], atol=1e-5, rtol=0)
        f, frame = FINGERS.index(paper["example_finger"]), paper["example_frame"]
        measured = trace["measured"][f, frame]
        self.assertGreater(abs(trace["directional"][f, frame] - measured), 3)
        self.assertGreater(abs(trace["transformer"][f, frame] - measured), 3)
        self.assertLess(abs(trace["hybrid"][f, frame] - measured), 0.5)

    def test_model_comparison_ranks_original_and_dense_mixer_scores_together(self):
        rows = paper_results()["comparison"]
        expected = [("Transformer", 7.4065), ("CNN", 7.6736),
                    ("Ridge FIR", 8.1819), ("CNN–LSTM", 8.4440), ("FIR", 8.5745),
                    ("LSTM", 8.7801), ("Mamba", 9.0993), ("RNN", 9.4868)]
        original = {name for name, _ in expected}
        self.assertEqual([(name, round(overall, 4)) for name, overall, _ in rows if name in original], expected)
        self.assertEqual([r[1] for r in rows], sorted(r[1] for r in rows))
        by_name = {name: fingers for name, _, fingers in rows}
        self.assertNotIn("FIR–Transformer hybrid", by_name)
        self.assertNotIn("Pretrained Transformer + FIR (learned gate)", by_name)
        self.assertEqual(len(by_name), 26)
        for name, rmse in (("shared weight", 6.3702), ("per-finger weights", 6.3836)):
            self.assertAlmostEqual(np.mean(by_name["Pretrained Transformer + directional ridge · " + name]), rmse, places=4)
        with (RESULTS / "within_subject_mixers.csv").open() as stream:
            source = list(csv.DictReader(stream))
        labels = {"directional": "Directional ridge", "transformer": "Transformer", "mamba2": "Mamba-2",
                  "multiscale_conv": "Multiscale convolution", "temporal": "Diagonal SSM",
                  "spatiotemporal": "Spatial + diagonal SSM", "selective_ssd": "Selective SSD",
                  "spatial_selective_ssd": "Spatial + selective SSD"}
        for model, label in list(labels.items()):
            if model != "directional":
                labels[model + "_blend"] = label + " + directional ridge"
        self.assertEqual(set(labels), {r["model"] for r in source})
        for name, label in labels.items():
            model_rows = [r for r in source if r["model"] == name]
            self.assertEqual(len(model_rows), 1000)
            finger_means = [np.mean([float(r["rmse_pct_mvc"]) for r in model_rows if r["finger"] == f])
                            for f in FINGERS]
            np.testing.assert_allclose(by_name[label], finger_means, atol=1e-6, rtol=0)
        for _, overall, fingers in rows:
            self.assertEqual(len(fingers), len(FINGERS))
            self.assertAlmostEqual(overall, np.mean(fingers))
        np.testing.assert_allclose(by_name["CNN"], [6.56, 7.73, 6.86, 6.91, 10.30], atol=0.005)

    def test_website_pairs_each_day_budget_and_wearer_with_the_published_comparison(self):
        with (CALIBRATION / "paired.csv").open() as stream:
            pairs = {(r["session"], r["calibration_s"], r["candidate"]): r for r in csv.DictReader(stream)
                     if r["reference"] == "directional" and r["reference_s"] == r["calibration_s"] and r["finger"] == "all"}
        for day in cohort():
            for budget, method in (("5", "update_finger"), ("25", "equal"), ("25", "update_finger"), ("5", "equal")):
                expected = pairs[day["session"], budget, method]
                result = day["comparisons"][method + "_" + budget]
                np.testing.assert_allclose([result["before"], result["after"], *result["interval"]],
                                           [float(expected["reference_rmse"]), float(expected["candidate_rmse"]),
                                            -float(expected["ci95_high"]), -float(expected["ci95_low"])])
                self.assertEqual(len(result["wearers"]), 20)
                self.assertAlmostEqual(np.mean(result["wearers"]), result["before"] - result["after"])
                self.assertEqual(result["improved"], int(expected["participants_improved"]))

    def test_wearable_model_table_uses_fresh_calibration_on_each_day(self):
        rows = dict(wearable_model_scores())
        self.assertEqual(len(rows), 9)
        for fit, expected in (("original fit", (10.89, 11.23)), ("replay fit", (10.93, 11.23))):
            for day, (alone, blend) in enumerate(rows[f"Directional ridge ({fit})"]):
                self.assertAlmostEqual(alone, expected[day], places=2)
                self.assertIsNone(blend)
        np.testing.assert_allclose(rows["Causal Transformer"], [(11.33, 10.52), (12.02, 10.99)], atol=0.005)
        np.testing.assert_allclose(rows["Mamba-2"], [(11.90, 10.70), (12.91, 11.26)], atol=0.005)

    def test_rotated_alpha_evidence_matches_each_wearer_and_the_paired_interval(self):
        with (CALIBRATION / "update_scores.csv").open() as stream:
            scores = list(csv.DictReader(stream))
        with (CALIBRATION / "update_paired.csv").open() as stream:
            pairs = {(r["session"], r["calibration_s"]): r for r in csv.DictReader(stream) if r["candidate"] == "update_rotated"}
        for day in cohort():
            for seconds in ("5", "25"):
                result = day["comparisons"]["rotated_" + seconds]
                subset = [r for r in scores if (r["session"], r["calibration_s"]) == (day["session"], seconds)]
                for person, change in enumerate(result["wearers"], 1):
                    original, rotated = [np.mean([float(r["rmse_pct_mvc"]) for r in subset
                                                  if r["subject"] == str(person) and r["method"] == method])
                                         for method in ("update_finger", "update_rotated")]
                    self.assertAlmostEqual(change, original - rotated)
                pair = pairs[day["session"], seconds]
                np.testing.assert_allclose([result["before"], result["after"], *result["interval"]],
                                           [float(pair["reference_rmse_pct_mvc"]), float(pair["candidate_rmse_pct_mvc"]),
                                            -float(pair["ci95_high"]), -float(pair["ci95_low"])])
                self.assertEqual(result["improved"], sum(x > 0 for x in result["wearers"]))

    def test_study_links_serve_the_corresponding_results_offline(self):
        page = self.client.get("/").get_data(as_text=True)
        for name, source in (("blend-scores", RESULTS / "directional_transfer/blend_scores.csv"),
                             ("blend-weights", RESULTS / "directional_transfer/blend_weights.csv"),
                             ("new-wearers", CALIBRATION / "paired.csv"),
                             ("within-person-mixers", RESULTS / "within_subject_mixers.csv"),
                             ("directional-transfer", RESULTS / "directional_transfer/within_scores.csv"),
                             ("dense-calibration", RESULTS / "directional_transfer/calibration_scores.csv"),
                             ("dense-settings", RESULTS / "directional_transfer/calibration_settings.csv"),
                             ("dense-paired", RESULTS / "directional_transfer/paired.csv"),
                             ("dense-history", RESULTS / "directional_transfer/day_two_history.csv"),
                             ("training-strategies", RESULTS / "within_person_transfer/comparison.csv"),
                             ("replay-calibration", DIRECTIONAL / "replay_scores.csv"),
                             ("update-weights", CALIBRATION / "update_paired.csv"),
                             ("fitted-alphas", CALIBRATION / "update_weights.csv"),
                             ("wearable-models", RESULTS / "spatiotemporal_force/summary.csv")):
            url = f"/studies/{name}.csv"
            self.assertIn(url, page)
            with self.client.get(url) as response:
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.data, source.read_bytes())
        self.assertEqual(self.client.get("/studies/missing.csv").status_code, 404)

    def test_replay_evidence_averages_held_out_trials_per_wearer(self):
        with (DIRECTIONAL / "replay_scores.csv").open() as stream:
            grouped = [r for r in csv.DictReader(stream) if r["protocol"] == "grouped"]
        for day in cohort():
            for seconds in ("5", "25"):
                result = day["comparisons"]["replay_" + seconds]
                rows = [r for r in grouped if (r["session"], r["calibration_s"]) == (day["session"], seconds)]
                expected = []
                for subject in range(1, 21):
                    scores = [r for r in rows if int(r["subject"]) == subject]
                    self.assertEqual(len(scores), 4 * len(FINGERS))
                    expected.append(np.mean([float(r["before_rmse_pct_mvc"]) - float(r["rmse_pct_mvc"]) for r in scores]))
                np.testing.assert_allclose(result["wearers"], expected)
                self.assertAlmostEqual(result["before"], np.mean([float(r["before_rmse_pct_mvc"]) for r in rows]))
                self.assertAlmostEqual(result["after"], np.mean([float(r["rmse_pct_mvc"]) for r in rows]))
                self.assertAlmostEqual(result["reduction"], np.mean(expected))
                self.assertEqual(result["improved"], sum(v > 0 for v in expected))

    def test_paired_replay_selection_and_correlation_match_the_held_out_traces(self):
        reductions = {}
        with (DIRECTIONAL / "replay_scores.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["protocol"] == "reference" and row["calibration_s"] == "25":
                    pair = int(row["subject"]), int(row["test_trial"])
                    reductions.setdefault(pair, []).append(float(row["before_rmse_pct_mvc"]) - float(row["rmse_pct_mvc"]))
        self.assertEqual(len(reductions), 12)
        self.assertEqual(max(reductions, key=lambda pair: np.mean(reductions[pair])), (20, 5))

        correlations = []
        for day in (1, 2):
            labels = (DIRECTIONAL / f"subject20_s{day}_t1_5hz.csv").read_text()
            result = self.client.post("/api/fit", data=dict(day=day, seconds=25, readings=labels)).get_json()
            measured, _, _, fitted = np.array(result["forces"])
            expected = [np.corrcoef(m, f)[0, 1] for m, f in zip(measured, fitted, strict=True)]
            np.testing.assert_allclose(result["correlation"], expected, atol=1e-6)
            correlations.append(expected)
        index = FINGERS.index("index")
        self.assertEqual(np.argmax(np.mean(correlations, axis=0)), index)
        np.testing.assert_allclose(np.array(correlations)[:, index], [0.866, 0.955], atol=0.0005)

    def test_both_budgets_match_each_published_trial_finger_score(self):
        rows = reference_scores(1)
        for seconds, count in ((5, 22), (25, 122)):
            response = self.client.post("/api/fit", data=dict(readings=self.labels, seconds=seconds))
            self.assertEqual(response.status_code, 200)
            result = response.get_json()
            self.assertEqual(result["paired"], count)
            for window in (5, 25):
                expected_rmse = np.mean([float(rows["replay", window, f]["rmse_pct_mvc"]) for f in FINGERS])
                self.assertAlmostEqual(result["window_rmse"][str(window)], expected_rmse)
            self.assertEqual(result["readings"], seconds * 5)
            self.assertEqual(len(result["time"]), 1060)
            self.assertIsNone(result["rows"][0]["rms_mv"])
            first_pair = result["rows"][3]
            data = example()[2]
            i = np.searchsorted(data["support_ends"], first_pair["sample"], side="right") - 1
            self.assertEqual(first_pair["end"], data["support_ends"][i])
            recent = data["support_x"][i, :16] * 1000
            np.testing.assert_allclose(first_pair["rms_mv"], [recent[8:].mean(), recent[:8].mean()])
            for f, finger in enumerate(FINGERS):
                for column, method in enumerate(("directional_population", "legacy_sparse", "replay")):
                    expected = rows[method, 0 if column == 0 else seconds, finger]
                    for metric in ("rmse", "mae"):
                        self.assertAlmostEqual(result["metrics"][metric][f][column],
                                               float(expected[metric + "_pct_mvc"]), places=10)
                for metric in ("rmse", "mae"):
                    before, _, after = result["metrics"][metric][f]
                    self.assertLess(after, before, (seconds, finger, metric))

    def test_day_two_replays_participant_20_trial_5_with_same_day_calibration(self):
        labels = (DIRECTIONAL / "subject20_s2_t1_5hz.csv").read_text()
        scores = reference_scores(2)
        for seconds in (5, 25):
            fields = dict(day=2, seconds=seconds, readings=labels)
            result = self.client.post("/api/fit", data=fields).get_json()
            for f, finger in enumerate(FINGERS):
                for column, method in enumerate(("directional_population", "legacy_sparse", "replay")):
                    row = scores[method, seconds if column else 0, finger]
                    for metric in ("mae", "rmse"):
                        self.assertAlmostEqual(result["metrics"][metric][f][column], float(row[metric + "_pct_mvc"]))
            self.assertEqual(self.client.post("/api/input", data=fields).get_json()["predictions"], result["forces"][1:])
        preview = self.client.get("/recording/day2/emg.f32").data
        self.assertEqual(preview, example(2)[2]["raw_preview_v"].astype("<f4").tobytes())
        self.assertNotEqual(preview, self.client.get("/recording/emg.f32").data)

    def test_replay_measurements_only_affect_scoring(self):
        fields = dict(seconds=25, readings=self.labels)
        original = self.client.post("/api/fit", data=fields).get_json()
        # Give the population curve a perfect reference. Personal predictions must still be the fitted curves.
        reference = np.array(original["forces"][1]).T
        with patch.dict(example(1)[2], measured_pct_mvc=reference):
            result = self.client.post("/api/fit", data=fields).get_json()
        self.assertEqual(result["forces"][1:], original["forces"][1:])
        for metric in ("rmse", "mae"):
            for before, _, after in result["metrics"][metric]:
                self.assertLess(before, 0.000051)  # The replay serializes traces to four decimals.
                self.assertGreater(after, before)

    def test_editing_one_late_reading_affects_only_the_long_fit(self):
        rows = list(csv.DictReader(StringIO(self.labels)))
        rows[-1]["thumb_v"] = str(float(rows[-1]["thumb_v"]) + 0.1)
        edited = StringIO()
        writer = csv.DictWriter(edited, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        for seconds in (5, 25):
            def curves(labels):
                return self.client.post("/api/fit", data=dict(seconds=seconds, readings=labels)).get_json()["forces"]
            original, changed = curves(self.labels), curves(edited.getvalue())
            self.assertEqual(original[:2], changed[:2])
            if seconds == 5:
                self.assertEqual(original, changed)
            else:
                self.assertNotEqual(original[3][0], changed[3][0])
                self.assertEqual(original, curves(self.labels))

    def test_raw_preview_and_adjusted_inputs_match_reprocessing_the_recording(self):
        directory = Path(__file__).resolve().parents[1] / "data/hyser/2.0.0/random_dataset/subject20_session1"
        if not (directory / "random_raw_sample5.dat").exists():
            self.skipTest("Run the example download for the raw-signal comparison")
        raw = read_emg(directory, 5)
        data = example()[2]
        response = self.client.get("/recording/emg.f32")
        preview = np.frombuffer(response.data, dtype="<f4").reshape(-1, len(data["preview_electrodes"]))
        channels = [ELECTRODES.index(name) for name in data["preview_electrodes"]]
        np.testing.assert_array_equal(preview, raw[:, channels].astype("<f4"))
        profiles, *_ = fit_profiles(self.labels, 25)
        for flexor, extensor in ((0.45, 1.85), (0, 0)):
            response = self.client.post("/api/input", data=dict(seconds=25, readings=self.labels,
                                                               flexor=flexor, extensor=extensor))
            result = response.get_json()
            self.assertEqual(set(result), {"predictions"})
            gain = [flexor if name.startswith("F") else extensor for name in ELECTRODES]
            ends, features = EMGStream().push(raw * gain, 0)
            positions = np.searchsorted(ends, data["time_s"] * EMG_HZ)
            for model, actual in zip(profiles, result["predictions"], strict=True):
                expected = percent_mvc(model.predict(features[positions]), data["mvc_scales"]).T
                np.testing.assert_allclose(actual, expected, atol=5.1e-5, rtol=0)

    def test_invalid_drafts_and_gains_report_errors(self):
        for path, fields in [
            ("/api/fit", {"seconds": "5", "readings": "\n".join(self.labels.splitlines()[:2])}),
            ("/api/fit", {"seconds": "ten", "readings": self.labels}),
            ("/api/input", {"seconds": "25", "readings": self.labels, "flexor": "nan"}),
        ]:
            response = self.client.post(path, data=fields)
            self.assertEqual(response.status_code, 400)
            self.assertTrue(response.get_json()["error"])
        self.assertEqual(self.client.post("/", data={"seconds": "25", "readings": "broken"}).status_code, 400)
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_retiming_a_reading_changes_only_windows_that_use_it(self):
        header = self.labels.splitlines()[0]
        def fit_at(sample):
            lines = [header, f"{sample},0.1,0.2,-0.1,-0.2,0.0", "25000,0.0,0.1,0.1,0.1,0.0"]
            response = self.client.post("/api/fit", data=dict(seconds=25, readings="\n".join(lines)))
            self.assertEqual(response.status_code, 200)
            return response.get_json()["window_rmse"]
        original = fit_at(1200)
        self.assertEqual(original, fit_at(1239))
        self.assertNotEqual(original["5"], fit_at(1240)["5"])
        late = fit_at(11000)
        self.assertIsNone(late["5"])
        self.assertNotEqual(original["25"], late["25"])


if __name__ == "__main__":
    unittest.main()
