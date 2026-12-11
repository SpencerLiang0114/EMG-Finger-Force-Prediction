import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
import unittest

from evaluate_wearable import grouped_folds
from force_signal import FINGERS


RESULTS = Path(__file__).resolve().parents[1] / "results/directional_transfer"


class DenseCalibrationTests(unittest.TestCase):
    def test_validation_choices_are_applied_to_every_held_out_trial(self):
        folds = dict(enumerate(grouped_folds(), 1))
        selected = defaultdict(set)
        with (RESULTS / "calibration_settings.csv").open() as source:
            for row in csv.DictReader(source):
                fold = int(row["fold"])
                groups = tuple(tuple(map(int, row[col].split())) for col in ("donors", "validation", "test"))
                self.assertEqual(groups, folds[fold])
                if row["selected"] == "1":
                    selected[row["protocol"], fold, int(row["calibration_s"])].add(row["method"])
        self.assertEqual(len(selected), 2 * 5 * 2)
        self.assertTrue(all(len(methods) == 1 for methods in selected.values()))

        scored = set()
        with (RESULTS / "calibration_scores.csv").open() as source:
            for row in csv.DictReader(source):
                protocol, fold, subject = row["protocol"], int(row["fold"]), int(row["subject"])
                seconds = int(row["calibration_s"])
                self.assertIn(subject, folds[fold][2])
                self.assertEqual(int(row["pairs"]), {0: 0, 5: 22, 25: 122}[seconds])
                self.assertEqual(int(row["n_windows"]), 1060)
                if seconds:
                    self.assertEqual(row["selected"] == "1", row["method"] in selected[protocol, fold, seconds])
                if row["selected"] == "1":
                    key = (protocol, int(row["session"]), subject, int(row["test_trial"]), row["finger"], seconds)
                    self.assertNotIn(key, scored)
                    scored.add(key)
        expected = {(p, day, s, trial, finger, sec)
                    for (p, day), s, trial, finger, sec in product(
                        (("first_time", 1), ("first_time", 2), ("returning", 2)),
                        range(1, 21), range(2, 6), FINGERS, (0, 5, 25))}
        self.assertEqual(scored, expected)
