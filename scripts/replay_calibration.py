# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["flask==3.1.2", "plotly==6.3.1", "numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Explore the recorded EMG, fit a wearer on trial 1 and predict their held-out trial 5."""

import argparse
from collections import defaultdict
import csv
from functools import cache
from io import StringIO
from itertools import product
from pathlib import Path

from flask import Flask, Response, abort, render_template, request, send_from_directory
import numpy as np
import plotly

from finger_hybrid import fir_fraction, predict_hybrid
from force_signal import EMG_HZ, FINGERS, HISTORY, WINDOW
from recording_io import parse_measurements
from reproduce_random import percent_mvc
from sparse_calibration import CalibrationModel, match_windows


RESULTS = Path(__file__).resolve().parents[1] / "results"
DIRECTIONAL = RESULTS / "directional_calibration"
HYBRID = RESULTS / "within_subject_hybrid"
CALIBRATION = RESULTS / "calibration_hybrid"
SPATIOTEMPORAL = RESULTS / "spatiotemporal_force"
LABELS = DIRECTIONAL / "subject20_s1_t1_5hz.csv"
app = Flask(__name__)


@cache
def example():
    signed = CalibrationModel.load(RESULTS / "sparse_calibration/calibrator.npz")
    directional = CalibrationModel.load(DIRECTIONAL / "calibrator.npz")
    with np.load(DIRECTIONAL / "subject20_s1_t5_replay.npz", allow_pickle=False) as data:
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
    scores_by_model = defaultdict(dict)
    for filename in ("random_fir_folds.csv", "within_subject_ridge.csv",
                     "within_subject_models.csv", "within_subject_architectures.csv"):
        with (RESULTS / filename).open() as stream:
            for row in csv.DictReader(stream):
                key = (int(row["subject"]), int(row["session"]), int(row["test_trial"]), row["finger"])
                scores_by_model[row.get("model", "fir")][key] = float(row["rmse_pct_mvc"])
    models = {name: np.array([scores[k] for k in keys]).reshape(20, 10, len(FINGERS)).mean(axis=1)
              for name, scores in scores_by_model.items()}
    fir, ridge, transformer = models["fir"], models["ridge"], models["transformer"]
    reduction = (fir - transformer).mean(axis=1)
    draws = np.random.default_rng(17).choice(reduction, size=(20_000, len(reduction)))
    ci = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    with (HYBRID / "paired.csv").open() as stream:
        hybrid = {r["finger"]: r for r in csv.DictReader(stream)
                  if (r["protocol"], r["reference"]) == ("leave_one_wearer_out", "transformer")}
    labels = {"fir": "FIR", "ridge": "Ridge FIR", "transformer": "Transformer", "mamba": "Mamba",
              "rnn": "RNN", "lstm": "LSTM", "cnn": "CNN", "cnn_lstm": "CNN–LSTM"}
    comparison = [(label, models[name].mean(), models[name].mean(axis=0)) for name, label in labels.items()]
    comparison.append(("FIR–Transformer hybrid", float(hybrid["all"]["hybrid_rmse"]),
                       [float(hybrid[f]["hybrid_rmse"]) for f in FINGERS]))
    comparison.sort(key=lambda row: row[1])
    with np.load(RESULTS / "within_subject_replay.npz") as data, np.load(HYBRID / "gates.npz") as gates:
        recording = {key: int(data[key]) for key in ("subject", "session", "trial")}
        table = gates["held_out_tables"][list(gates["held_out_subjects"]).index(recording["subject"])]
        measured = data["measured"]
        curves = {name: data[name] for name in ("fir", "transformer")}
        curves["hybrid"] = predict_hybrid(curves["fir"], curves["transformer"], table)
        trace = {name: values.T.round(5).tolist() for name, values in {"measured": measured, **curves}.items()}
        trace["time"] = data["time_s"].tolist()
        trace["rmse"] = {name: np.sqrt(np.mean((values - measured)**2, axis=0)).tolist()
                         for name, values in curves.items()}
        trace["fir_share"] = fir_fraction(curves["fir"], curves["transformer"], table).T.round(6).tolist()
        trace["gate_tables"] = table.tolist()
        example_frame = int(np.argmin(np.abs(data["time_s"] - 15)))
        knots = gates["knots"].astype(int).tolist()
    # Rank wearers first, then select the lowest-error finger trace that beats both branches.
    scores = defaultdict(dict)
    wearer_errors = defaultdict(list)
    with (HYBRID / "scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            model = row["model"]
            if model in ("adaptive_hybrid", "fir", "transformer"):
                subject = int(row["subject"])
                key = (subject, int(row["session"]), int(row["test_trial"]), row["finger"])
                error = float(row["rmse_pct_mvc"])
                scores[key][model] = error
                if model == "adaptive_hybrid":
                    wearer_errors[subject].append(error)
    wearer_means = {subject: np.mean(errors) for subject, errors in wearer_errors.items()}
    best = min(wearer_means, key=wearer_means.get)
    winners = [(v["adaptive_hybrid"], key) for key, v in scores.items()
               if key[0] == best and v["adaptive_hybrid"] < min(v["fir"], v["transformer"])]
    _, (subject, session, trial, chart_finger) = min(winners)
    selected = (subject, session, trial)
    with np.load(HYBRID / "expert_predictions.npz") as archive, np.load(HYBRID / "gates.npz") as gates:
        index = list(map(tuple, archive["keys"])).index(selected)
        signals = {name: archive[name][index].astype(float) for name in ("fir", "transformer", "measured")}
        table = gates["held_out_tables"][list(gates["held_out_subjects"]).index(best)]
        signals["hybrid"] = predict_hybrid(signals["fir"], signals["transformer"], table)
    chart = {name: values.T.round(5).tolist() for name, values in signals.items()}
    chart["rmse"] = {name: np.sqrt(np.mean((signals[name] - signals["measured"])**2, axis=0)).tolist()
                     for name in ("fir", "transformer", "hybrid")}
    gains = [-float(hybrid[f]["delta_points"]) for f in FINGERS]
    return dict(fir=fir.mean(), ridge=ridge.mean(), transformer=transformer.mean(), cnn=models["cnn"].mean(), points=reduction.mean(),
                ridge_reduction=(ridge - transformer).mean(),
                percent=100 * reduction.mean() / fir.mean(), improved=int((reduction > 0).sum()), ci=ci,
                comparison=comparison,
                hybrid=hybrid["all"], gains=gains, knots=knots, example_frame=example_frame,
                trace=trace, recording=recording, chart=chart, chart_record=selected, chart_finger=chart_finger, best_mean=wearer_means[best])


@cache
def wearable_model_scores():
    with (SPATIOTEMPORAL / "summary.csv").open() as stream:
        scores = {(row["model"], int(row["session"])): float(row["rmse_pct_mvc"])
                  for row in csv.DictReader(stream) if row["calibration_s"] == "25"}
    models = (("directional", "Directional ridge"), ("transformer", "Causal Transformer"),
              ("mamba2", "Mamba-2"), ("multiscale_conv", "Multiscale convolution"),
              ("temporal", "Diagonal SSM"), ("spatiotemporal", "Spatial + diagonal SSM"),
              ("selective_ssd", "Selective SSD"), ("spatial_selective_ssd", "Spatial + selective SSD"))
    rows = []
    for model, label in models:
        days = []
        for day in (1, 2):
            blend = None if model == "directional" else scores[model + "_blend", day]
            days.append((scores[model, day], blend))
        rows.append((label, days))
    return rows


@cache
def cohort():
    with (DIRECTIONAL / "paired.csv").open() as stream:
        effects = {(r["session"], r["calibration_s"], r["reference"], r["candidate"]): r for r in csv.DictReader(stream)}
    days = [effects[day, "25", "legacy_sparse", "anatomical"] for day in ("1", "2")]
    methods = {("5", "update_finger"), ("25", "equal")}
    with (CALIBRATION / "paired.csv").open() as stream:
        hybrids = {(r["session"], r["calibration_s"], r["candidate"]): r for r in csv.DictReader(stream)
                   if r["reference"] == "directional" and r["finger"] == "all" and r["reference_s"] == r["calibration_s"]
                   and r["candidate"] in ("update_finger", "equal")}
    by_wearer = defaultdict(list)
    with (DIRECTIONAL / "scores.csv").open() as stream:
        for r in csv.DictReader(stream):
            if (r["protocol"], r["calibration_s"]) == ("grouped", "25") and r["method"] in ("legacy_sparse", "anatomical"):
                by_wearer[r["session"], "25", int(r["subject"]), r["method"]].append(float(r["rmse_pct_mvc"]))
    with (CALIBRATION / "scores.csv").open() as stream:
        scored = methods | {("5", "directional"), ("25", "directional")}
        for r in csv.DictReader(stream):
            if (r["calibration_s"], r["model"]) in scored:
                by_wearer[r["session"], r["calibration_s"], int(r["subject"]), r["model"]].append(float(r["rmse_pct_mvc"]))
    for day in days:
        session = day["session"]
        day["per_finger_25s_rmse"] = float(hybrids[session, "25", "update_finger"]["candidate_rmse"])
        day["comparisons"] = {}
        for seconds, model, baseline in (("5", "update_finger", "directional"), ("25", "equal", "directional"),
                                        ("25", "anatomical", "legacy_sparse")):
            if model == "anatomical":
                row = day
                before, after = row["reference_rmse_pct_mvc"], row["candidate_rmse_pct_mvc"]
            else:
                row = hybrids[session, seconds, model]
                before, after = row["reference_rmse"], row["candidate_rmse"]
            differences = [np.mean(by_wearer[session, seconds, person, baseline]) -
                           np.mean(by_wearer[session, seconds, person, model]) for person in range(1, 21)]
            day["comparisons"][model] = dict(
                before=float(before), after=float(after),
                reduction=-float(row["delta_points"]), interval=[-float(row["ci95_high"]), -float(row["ci95_low"])],
                improved=int(np.count_nonzero(np.asarray(differences) > 0)), wearers=differences)
    return days


@cache
def returning_wearers():
    with (CALIBRATION / "transfer_paired.csv").open() as stream:
        return {(int(r["calibration_s"]), r["reference"], r["candidate"]): r
                for r in csv.DictReader(stream) if r["finger"] == "all"}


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
                           wearable_scores=wearable_model_scores(),
                           transfer=returning_wearers(), electrodes=data["preview_electrodes"].tolist(), hz=EMG_HZ,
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


@app.get("/studies/<study>.csv")
def study_scores(study):
    files = {"finger-hybrid": (HYBRID, "paired.csv"), "new-wearers": (CALIBRATION, "paired.csv"),
             "returning-wearers": (CALIBRATION, "transfer_paired.csv"),
             "wearable-models": (SPATIOTEMPORAL, "summary.csv")}
    if study not in files:
        abort(404)
    return send_from_directory(*files[study], as_attachment=True, download_name=study + ".csv")


@app.get("/plotly.min.js")
def plot_library():
    return send_from_directory(Path(plotly.__file__).parent / "package_data", "plotly.min.js")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8050)
    app.run(host="127.0.0.1", port=parser.parse_args().port)
