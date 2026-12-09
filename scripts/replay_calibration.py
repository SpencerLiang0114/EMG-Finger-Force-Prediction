# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["flask==3.1.2", "plotly==6.3.1", "numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Refit both calibrators on trial 1 and replay their predictions on participant 18's second trial."""

import argparse
import csv
from functools import cache
from io import StringIO
from pathlib import Path

from flask import Flask, render_template, request, send_from_directory
import numpy as np
import plotly

from force_signal import EMG_HZ, FINGERS
from recording_io import parse_measurements
from reproduce_random import percent_mvc
from sparse_calibration import CalibrationModel, match_windows


RESULTS = Path(__file__).resolve().parents[1] / "results"
LABELS = RESULTS / "sparse_calibration/subject18_s1_t1_5hz.csv"
app = Flask(__name__)


@cache
def example():
    old = CalibrationModel.load(RESULTS / "sparse_calibration/calibrator.npz")
    new = CalibrationModel.load(RESULTS / "directional_calibration/calibrator.npz")
    with np.load(RESULTS / "directional_calibration/replay.npz", allow_pickle=False) as data:
        return old, new, dict(data)


def replay(readings, seconds):
    old, new, data = example()
    samples, volts = parse_measurements(StringIO(readings))
    if seconds not in (5, 25):
        raise ValueError("Choose a 5 or 25 second calibration window.")
    if samples[-1] >= data["support_ends"][-1]:
        raise ValueError(f"Trial 1 timestamps must be between 0 and {data['support_ends'][-1] - 1} EMG samples.")
    keep = samples < seconds * EMG_HZ
    x, y = match_windows(data["support_ends"], data["support_x"], samples[keep], volts[keep])
    profiles = [new.base]
    for model in (old, new):
        session = model.start()
        session.add_pairs(x, y)
        profiles.append(session.fit())

    measured = data["measured_pct_mvc"]
    curves = [measured]
    for profile in profiles:
        curves.append(percent_mvc(profile.predict(data["query_x"]), data["mvc_scales"]))
    errors = np.stack([np.sqrt(np.mean((curve - measured)**2, axis=0)) for curve in curves[1:]], axis=1)
    chart = dict(time=data["time_s"].tolist(), forces=[curve.T.round(4).tolist() for curve in curves])
    return dict(readings=int(keep.sum()), paired=len(y), chart=chart,
                scores=list(zip(FINGERS, errors.tolist(), strict=True)), mean=errors.mean(axis=0).tolist())


@cache
def cohort():
    with (RESULTS / "directional_calibration/paired.csv").open() as stream:
        return [row for row in csv.DictReader(stream)
                if (row["calibration_s"], row["reference"]) == ("25", "legacy_sparse")]


@app.route("/", methods=["GET", "POST"])
def index():
    readings = LABELS.read_text() if request.method == "GET" else request.form.get("readings", "")
    seconds = 25 if request.method == "GET" else request.form.get("seconds", type=int)
    try:
        result = replay(readings, seconds)
    except (ValueError, csv.Error) as exc:
        return render_template("calibration.html", readings=readings, seconds=seconds, error=str(exc)), 400
    return render_template("calibration.html", readings=readings, seconds=seconds, result=result, cohort=cohort())


@app.get("/plotly.min.js")
def plot_library():
    return send_from_directory(Path(plotly.__file__).parent / "package_data", "plotly.min.js")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8050)
    app.run(host="127.0.0.1", port=parser.parse_args().port)
