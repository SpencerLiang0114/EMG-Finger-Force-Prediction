# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["flask==3.1.2", "plotly==6.3.1", "numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Explore the recorded EMG, fit a wearer on trial 1 and predict their held-out trial 2."""

import argparse
from collections import defaultdict
import csv
from functools import cache
from io import StringIO
from itertools import product
from pathlib import Path

from flask import Flask, Response, render_template, request, send_from_directory
import numpy as np
import plotly

from force_signal import EMG_HZ, FINGERS, HISTORY, WINDOW
from recording_io import parse_measurements
from reproduce_random import percent_mvc
from sparse_calibration import CalibrationModel, match_windows


RESULTS = Path(__file__).resolve().parents[1] / "results"
DIRECTIONAL = RESULTS / "directional_calibration"
LABELS = RESULTS / "sparse_calibration/subject18_s1_t1_5hz.csv"
app = Flask(__name__)


@cache
def example():
    signed = CalibrationModel.load(RESULTS / "sparse_calibration/calibrator.npz")
    directional = CalibrationModel.load(DIRECTIONAL / "calibrator.npz")
    with np.load(DIRECTIONAL / "replay.npz", allow_pickle=False) as data:
        return signed, directional, dict(data)


def window_pairs(data, samples, volts, seconds):
    keep = samples < seconds * EMG_HZ
    x, y = match_windows(data["support_ends"], data["support_x"], samples[keep], volts[keep])
    return x, y, int(keep.sum())


def fit_wearer(model, x, y):
    session = model.start()
    session.add_pairs(x, y)
    return session.fit()


def fit_profiles(readings, seconds):
    signed, directional, data = example()
    samples, volts = parse_measurements(StringIO(readings))
    if seconds not in (5, 25):
        raise ValueError("Choose a 5 or 25 second calibration window.")
    if samples[-1] >= data["support_ends"][-1]:
        raise ValueError(f"Trial 1 timestamps must be between 0 and {data['support_ends'][-1] - 1} EMG samples.")
    x, y, count = window_pairs(data, samples, volts, seconds)
    profiles = [directional.base, fit_wearer(signed, x, y), fit_wearer(directional, x, y)]
    return profiles, samples, volts, count, len(y)


def prediction_curves(profiles, flexor=1.0, extensor=1.0):
    _, _, data = example()
    features = data["query_x"]
    if (flexor, extensor) != (1.0, 1.0):
        if not all(0 <= g <= 2 for g in (flexor, extensor)):
            raise ValueError("EMG gain must be between 0 and 2.")
        # A constant nonnegative gain commutes with the causal filters, RMS and window means.
        gain = [flexor if name.startswith("F") else extensor for name in profiles[0].electrodes]
        features = features * np.tile(gain, 3)
    return [percent_mvc(profile.predict(features), data["mvc_scales"]) for profile in profiles]


def replay(readings, seconds):
    _, directional, data = example()
    profiles, samples, volts, count, paired = fit_profiles(readings, seconds)
    measured = data["measured_pct_mvc"]
    predictions = prediction_curves(profiles)
    errors = np.array(predictions) - measured
    # Keep one error per finger and method. The trial summary weights all five fingers equally.
    metrics = {"rmse": np.sqrt(np.mean(errors**2, axis=1)).T.tolist(),
               "mae": np.mean(np.abs(errors), axis=1).T.tolist()}
    other = 25 if seconds == 5 else 5
    x, y, _ = window_pairs(data, samples, volts, other)
    window_rmse = {seconds: float(np.mean([row[2] for row in metrics["rmse"]])), other: None}
    if len(y):
        curve, = prediction_curves([fit_wearer(directional, x, y)])
        window_rmse[other] = float(np.sqrt(np.mean((curve - measured)**2, axis=0)).mean())
    ends = data["support_ends"]
    flexors = np.array([name.startswith("F") for name in profiles[0].electrodes])
    editor = []
    for at, force in zip(samples, volts, strict=True):
        i = np.searchsorted(ends, at, side="right") - 1
        end = int(ends[i]) if i >= 0 and at - ends[i] < WINDOW else None
        rms_mv = None
        if end is not None:
            recent = data["support_x"][i, :len(flexors)] * 1000
            rms_mv = [float(recent[flexors].mean()), float(recent[~flexors].mean())]
        editor.append(dict(sample=int(at), volts=force.tolist(), end=end, rms_mv=rms_mv))
    return dict(seconds=seconds, readings=count, paired=paired, rows=editor, metrics=metrics, window_rmse=window_rmse,
                time=data["time_s"].tolist(), forces=[c.T.round(4).tolist() for c in [measured, *predictions]])


@cache
def paper_results():
    # Pair methods by participant, session, trial and finger, independently of CSV row order.
    keys = list(product(range(1, 21), (1, 2), range(1, 6), FINGERS))
    models = []
    for filename, model in (("random_fir_folds.csv", None), ("within_subject_ridge.csv", "ridge"),
                            ("within_subject_ridge_intercept.csv", "ridge_intercept"),
                            ("within_subject_models.csv", "transformer")):
        with (RESULTS / filename).open() as stream:
            scores = {(int(r["subject"]), int(r["session"]), int(r["test_trial"]), r["finger"]): float(r["rmse_pct_mvc"])
                      for r in csv.DictReader(stream) if model is None or r["model"] == model}
        trial_scores = np.array([scores[key] for key in keys]).reshape(20, 10, len(FINGERS))
        models.append(trial_scores.mean(axis=1))
    fir, ridge, intercept, transformer = models
    reduction = (fir - transformer).mean(axis=1)
    draws = np.random.default_rng(17).choice(reduction, size=(20_000, len(reduction)))
    ci = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    with np.load(RESULTS / "within_subject_replay.npz", allow_pickle=False) as data:
        trace = {name: data[name].T.round(5).tolist() for name in ("measured", "fir", "transformer")}
        trace["time"] = data["time_s"].tolist()
        trace["rmse"] = {name: np.sqrt(np.mean((data[name] - data["measured"])**2, axis=0)).tolist()
                         for name in ("fir", "transformer")}
        recording = {key: int(data[key]) for key in ("subject", "session", "trial")}
    return dict(fir=fir.mean(), ridge=ridge.mean(), transformer=transformer.mean(), points=reduction.mean(),
                ridge_reduction=(ridge - transformer).mean(), ridge_intercept=intercept.mean(),
                intercept_lead=(transformer - intercept).mean(),
                percent=100 * reduction.mean() / fir.mean(), improved=int((reduction > 0).sum()), ci=ci,
                fingers=list(zip(FINGERS, fir.mean(axis=0), intercept.mean(axis=0), transformer.mean(axis=0), strict=True)),
                trace=trace, recording=recording)


@cache
def cohort():
    with (DIRECTIONAL / "paired.csv").open() as stream:
        effects = {(r["session"], r["calibration_s"], r["reference"], r["candidate"]): r for r in csv.DictReader(stream)}
    days = [effects[day, "25", "legacy_sparse", "anatomical"] for day in ("1", "2")]
    by_wearer = defaultdict(list)
    with (DIRECTIONAL / "scores.csv").open() as stream:
        for r in csv.DictReader(stream):
            if (r["protocol"], r["calibration_s"]) == ("grouped", "25") and r["method"] in ("legacy_sparse", "anatomical"):
                by_wearer[r["session"], int(r["subject"]), r["method"]].append(float(r["rmse_pct_mvc"]))
    for day in days:
        session = day["session"]
        day["short_fit"] = effects[session, "5", "anatomical", "prior_floor"]
        day["population_rmse"] = effects[session, "5", "directional_population", "prior_floor"]["reference_rmse_pct_mvc"]
        day["wearers"] = [
            float(np.mean(by_wearer[session, person, "legacy_sparse"]) - np.mean(by_wearer[session, person, "anatomical"]))
            for person in range(1, int(day["participants"]) + 1)
        ]
    return days


@app.route("/", methods=["GET", "POST"])
def index():
    default = LABELS.read_text()
    readings = default if request.method == "GET" else request.form.get("readings", "")
    seconds = 25 if request.method == "GET" else request.form.get("seconds", type=int)
    error = None
    try:
        result = replay(readings, seconds)
    except (ValueError, csv.Error) as exc:
        result, error = None, str(exc)
    data = example()[2]
    return render_template("calibration.html", readings=readings, default_readings=default, seconds=seconds,
                           result=result, error=error, fingers=FINGERS, cohort=cohort(), paper=paper_results(),
                           electrodes=data["preview_electrodes"].tolist(), hz=EMG_HZ,
                           history_samples=HISTORY * WINDOW, window_samples=WINDOW), 400 if error else 200


@app.post("/api/fit")
def refit():
    try:
        return replay(request.form.get("readings", ""), request.form.get("seconds", type=int))
    except (ValueError, csv.Error) as exc:
        return {"error": str(exc)}, 400


@app.post("/api/input")
def adjust_input():
    try:
        profiles, *_ = fit_profiles(request.form.get("readings", ""), request.form.get("seconds", type=int))
        flexor = float(request.form.get("flexor", "1"))
        extensor = float(request.form.get("extensor", "1"))
        curves = prediction_curves(profiles, flexor, extensor)
        return {"predictions": [c.T.round(4).tolist() for c in curves]}
    except (ValueError, csv.Error) as exc:
        return {"error": str(exc)}, 400


@app.get("/recording/emg.f32")
def raw_preview():
    return Response(example()[2]["raw_preview_v"].astype("<f4", copy=False).tobytes(), mimetype="application/octet-stream")


@app.get("/benchmark.csv")
def benchmark():
    return send_from_directory(DIRECTIONAL, "paired.csv", as_attachment=True)


@app.get("/plotly.min.js")
def plot_library():
    return send_from_directory(Path(plotly.__file__).parent / "package_data", "plotly.min.js")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8050)
    app.run(host="127.0.0.1", port=parser.parse_args().port)
