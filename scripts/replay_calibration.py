# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["flask==3.1.2", "plotly==6.3.1", "numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Explore the recorded EMG, fit a wearer on trial 1 and predict their held-out trial 5."""

import argparse
from collections import defaultdict
import csv
from functools import cache
from itertools import product
import json
from pathlib import Path

from flask import Flask, Response, abort, render_template, request, send_from_directory, url_for
import numpy as np
import plotly

from force_signal import EMG_HZ, FINGERS, HISTORY, WINDOW
from replay_model import DIRECTIONAL, RESULTS, adjusted_predictions, example, replay


HYBRID = RESULTS / "within_subject_hybrid"
CALIBRATION = RESULTS / "calibration_hybrid"
DENSE = RESULTS / "directional_transfer"
TRAINING = RESULTS / "within_person_transfer"
DENSE_METHODS = {"selected": "Validation-selected method", "affine": "Shared branch gain and offset",
                 "branch_affine": "Separate branch gains and offset", "readouts": "Full readout update",
                 "grid": "Per-finger update · 0.25 grid", "rotated": "Per-finger update · trial rotation"}
SPATIOTEMPORAL = RESULTS / "spatiotemporal_force"
MIXER_LABELS = {"mamba2": "Mamba-2", "multiscale_conv": "Multiscale convolution",
                "temporal": "Diagonal SSM", "spatiotemporal": "Spatial + diagonal SSM",
                "selective_ssd": "Selective SSD", "spatial_selective_ssd": "Spatial + selective SSD"}
app = Flask(__name__)


def paired_scores(before, after):
    """Pair wearer means and resample whole wearers, as in the calibration studies."""
    reduction = before - after
    draws = np.random.default_rng(17).integers(len(before), size=(20_000, len(before)))
    interval = np.percentile(reduction[draws].mean(axis=1), [2.5, 97.5])
    return dict(before=before.mean(), after=after.mean(), reduction=reduction.mean(),
                interval=interval.tolist(), improved=int((reduction > 0).sum()),
                wearers=reduction.tolist(), scores=np.column_stack((before, after)).tolist())


@cache
def paper_results():
    # Pair methods by participant, session, trial and finger, independently of CSV row order.
    keys = list(product(range(1, 21), (1, 2), range(1, 6), FINGERS))
    scores_by_model = defaultdict(dict)
    for filename in ("random_fir_folds.csv", "within_subject_ridge.csv",
                     "within_subject_models.csv", "within_subject_architectures.csv", "within_subject_mixers.csv"):
        with (RESULTS / filename).open() as stream:
            for row in csv.DictReader(stream):
                if filename == "within_subject_mixers.csv" and row["model"] == "transformer":
                    continue  # The mixer study reuses the existing Transformer's predictions.
                key = (int(row["subject"]), int(row["session"]), int(row["test_trial"]), row["finger"])
                scores_by_model[row.get("model", "fir")][key] = float(row["rmse_pct_mvc"])
    with (DENSE / "within_scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["model"] in ("transfer_transformer", "transfer_blend"):
                key = (int(row["subject"]), int(row["session"]), int(row["test_trial"]), row["finger"])
                scores_by_model[row["model"]][key] = float(row["rmse_pct_mvc"])
    with (DENSE / "blend_scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["model"] in ("learned_shared", "learned_finger"):
                key = (int(row["subject"]), int(row["session"]), int(row["test_trial"]), row["finger"])
                scores_by_model[row["model"]][key] = float(row["rmse_pct_mvc"])
    with (DENSE / "blend_paired.csv").open() as stream:
        weight_comparisons = list(csv.DictReader(stream))
    models = {name: np.array([scores[k] for k in keys]).reshape(20, 10, len(FINGERS)).mean(axis=1)
              for name, scores in scores_by_model.items()}
    blend = models["transfer_blend"]
    paired = paired_scores(models["transformer_blend"].mean(axis=1), blend.mean(axis=1))
    labels = {"fir": "FIR", "ridge": "Ridge FIR", "transformer": "Transformer", "mamba": "Mamba",
              "rnn": "RNN", "lstm": "LSTM", "cnn": "CNN", "cnn_lstm": "CNN–LSTM",
              "directional": "Directional ridge", **MIXER_LABELS}
    for name in ("transformer", *MIXER_LABELS):
        labels[name + "_blend"] = labels[name] + " + directional ridge"
    labels.update(learned_shared="Pretrained Transformer + directional ridge · shared weight",
                  learned_finger="Pretrained Transformer + directional ridge · per-finger weights",
                  transfer_transformer="Pretrained + fine-tuned Transformer",
                  transfer_blend="Pretrained Transformer + directional ridge · 50/50")
    comparison = [(label, models[name].mean(), models[name].mean(axis=0)) for name, label in labels.items()]
    comparison.sort(key=lambda row: row[1])
    with np.load(RESULTS / "within_subject_replay.npz") as data:
        recording = {key: int(data[key]) for key in ("subject", "session", "trial")}
        finger = str(data["finger"])
        curves = {key: data[key].astype(float) for key in ("measured", "transformer", "flexion", "extension")}
        curves["directional"] = curves["extension"] - curves["flexion"]
        curves["hybrid"] = (curves["directional"] + curves["transformer"]) / 2
        trace = {name: values.T.round(5).tolist() for name, values in curves.items()}
        trace["time"] = data["time_s"].tolist()
        trace["rmse"] = {name: np.sqrt(np.mean((curves[name] - curves["measured"])**2, axis=0)).tolist()
                         for name in ("directional", "transformer", "hybrid")}
        f = FINGERS.index(finger)
        measured = curves["measured"][:, f]
        ridge_error = np.abs(curves["directional"][:, f] - measured)
        transformer_error = np.abs(curves["transformer"][:, f] - measured)
        blend_error = np.abs(curves["hybrid"][:, f] - measured)
        frame = int(np.argmax(np.minimum(ridge_error, transformer_error) - blend_error))
    return dict(comparison=comparison, blend=blend.mean(), directional=models["directional"].mean(),
                previous=paired["before"], fir=models["fir"].mean(), paired=paired,
                weight_comparisons=weight_comparisons,
                transformer=models["transfer_transformer"].mean(), gains=(models["transfer_transformer"] - blend).mean(axis=0),
                trials=len(keys) // len(FINGERS), participants=len(blend), improved=paired["improved"],
                reduction=paired["reduction"], interval=paired["interval"], trace=trace, recording=recording,
                example_finger=finger, example_frame=frame, best_mean=blend[recording["subject"] - 1].mean())


@cache
def wearable_model_scores():
    with (SPATIOTEMPORAL / "summary.csv").open() as stream:
        scores = {(row["model"], int(row["session"])): float(row["rmse_pct_mvc"])
                  for row in csv.DictReader(stream) if row["calibration_s"] == "25"}
    models = (("directional", "Directional ridge (original fit)"), ("transformer", "Causal Transformer"),
              *MIXER_LABELS.items())
    rows = [("Directional ridge (replay fit)", [(day["comparisons"]["replay_25"]["after"], None) for day in cohort()])]
    for model, label in models:
        days = []
        for day in (1, 2):
            blend = None if model == "directional" else scores[model + "_blend", day]
            days.append((scores[model, day], blend))
        rows.append((label, days))
    return rows


def wearer_means(rows):
    return np.array([np.mean(rows[person]) for person in range(1, 21)])


@cache
def cohort():
    by_wearer = defaultdict(lambda: defaultdict(list))
    for path, methods in ((DIRECTIONAL / "scores.csv", ("legacy_sparse", "anatomical")),
                          (CALIBRATION / "scores.csv", ("directional", "equal", "update_finger")),
                          (CALIBRATION / "update_scores.csv", ("update_rotated",))):
        with path.open() as stream:
            for r in csv.DictReader(stream):
                method = r.get("method", r.get("model"))
                if r.get("protocol", "grouped") == "grouped" and method in methods:
                    by_wearer[r["session"], r["calibration_s"], method][int(r["subject"])].append(float(r["rmse_pct_mvc"]))
    with (DIRECTIONAL / "replay_scores.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["protocol"] == "grouped":
                for method, field in (("population", "before_rmse_pct_mvc"), ("replay", "rmse_pct_mvc")):
                    by_wearer[r["session"], r["calibration_s"], method][int(r["subject"])].append(float(r[field]))

    days = []
    for day in ("1", "2"):
        comparisons = {}
        for seconds in ("5", "25"):
            for key, baseline, method in (("replay", "population", "replay"), ("anatomical", "legacy_sparse", "anatomical"),
                                          ("equal", "directional", "equal"), ("update_finger", "directional", "update_finger"),
                                          ("rotated", "update_finger", "update_rotated")):
                comparisons[key + "_" + seconds] = paired_scores(
                    wearer_means(by_wearer[day, seconds, baseline]), wearer_means(by_wearer[day, seconds, method]))
        days.append(dict(session=day, comparisons=comparisons))
    return days


@cache
def update_comparisons():
    with (CALIBRATION / "update_paired.csv").open() as stream:
        return {(r["session"], r["calibration_s"], r["candidate"]): r for r in csv.DictReader(stream)}


@cache
def dense_results():
    by_wearer = defaultdict(lambda: defaultdict(list))
    with (DENSE / "calibration_scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            group = row["protocol"] + "_" + row["session"]
            seconds, person, score = row["calibration_s"], int(row["subject"]), float(row["rmse_pct_mvc"])
            by_wearer[group, seconds, row["method"]][person].append(score)
            if row["selected"] == "1" and seconds != "0":
                by_wearer[group, seconds, "selected"][person].append(score)

    means = {key: wearer_means(rows) for key, rows in by_wearer.items()}
    scores, effects = {}, {}
    for (group, seconds, method), values in means.items():
        scores.setdefault(group, {}).setdefault(seconds, {})[method] = values.mean()
        if seconds != "0":
            effects.setdefault(group, {}).setdefault(seconds, {})[method] = paired_scores(means[group, "0", "frozen"], values)
    return scores, effects


@cache
def training_scores():
    with (TRAINING / "summary.csv").open() as stream:
        summary = {}
        for row in csv.DictReader(stream):
            if row["finger"] == "all":
                summary.setdefault(row["strategy"], {})[row["model"]] = float(row["rmse_pct_mvc"])
        return summary


@app.get("/dense-calibration.json")
def dense_trace():
    with np.load(DENSE / "calibration_replay.npz") as archive:
        payload = {"time": archive["time_s"].tolist()}
        for key in archive.files:
            if key.startswith(("first_time_", "returning_")) and not key.endswith("_selected"):
                values = archive[key]
                payload[key] = str(values) if key.endswith("_method") else values.T.round(5).tolist()
    return payload


@cache
def default_recording(day):
    readings = (DIRECTIONAL / f"subject20_s{day}_t1_5hz.csv").read_text()
    return dict(defaultReadings=readings, result=replay(readings, 25, day))


@app.route("/", methods=["GET", "POST"])
def index(*, pages=False):
    day = request.form.get("day", "1")
    if day not in ("1", "2"):
        abort(400)
    day = int(day)
    recordings = {n: default_recording(n) for n in (1, 2)}
    data = example(day)[2]
    readings = recordings[day]["defaultReadings"]
    result = recordings[day]["result"]
    seconds, error = 25, None
    if request.method == "POST":
        readings = request.form.get("readings", "")
        seconds = request.form.get("seconds", type=int)
        try:
            result = replay(readings, seconds, day)
        except (ValueError, csv.Error) as exc:
            result, error = None, str(exc)
        recordings[day] = {**recordings[day], "result": result}

    def asset_url(endpoint, **values):
        path = url_for(endpoint, **values)
        return path.lstrip("/") if pages else path

    dense_scores, dense_effects = dense_results()
    return render_template("calibration.html", url_for=asset_url, pages=pages, readings=readings,
                           dense_methods=DENSE_METHODS, dense_scores=dense_scores, dense_effects=dense_effects,
                           training_scores=training_scores(),
                           preprocessing=json.loads((RESULTS / "preprocessing_example.json").read_text()),
                           recordings=recordings, replay_day=day, seconds=seconds, result=result, error=error, fingers=FINGERS, cohort=cohort(), paper=paper_results(),
                           wearable_scores=wearable_model_scores(), updates=update_comparisons(),
                           electrodes=data["preview_electrodes"].tolist(), hz=EMG_HZ,
                           history_samples=HISTORY * WINDOW, window_samples=WINDOW), 400 if error else 200


@app.post("/api/fit")
def refit():
    try:
        return replay(request.form.get("readings", ""), request.form.get("seconds", type=int),
                      int(request.form.get("day", 1)))
    except (ValueError, csv.Error) as exc:
        return {"error": str(exc)}, 400


@app.post("/api/input")
def adjust_input():
    try:
        flexor = float(request.form.get("flexor", "1"))
        extensor = float(request.form.get("extensor", "1"))
        return adjusted_predictions(request.form.get("readings", ""), request.form.get("seconds", type=int),
                                    flexor, extensor, int(request.form.get("day", 1)))
    except (ValueError, csv.Error) as exc:
        return {"error": str(exc)}, 400


@app.get("/recording/emg.f32", defaults={"day": 1})
@app.get("/recording/day<int:day>/emg.f32")
def raw_preview(day):
    if day not in (1, 2):
        abort(404)
    return Response(example(day)[2]["raw_preview_v"].astype("<f4", copy=False).tobytes(), mimetype="application/octet-stream")


@app.get("/benchmark.csv")
def benchmark():
    return send_from_directory(DIRECTIONAL, "paired.csv", as_attachment=True)


@app.get("/studies/<study>.csv")
def study_scores(study):
    files = {"finger-hybrid": (HYBRID, "paired.csv"), "new-wearers": (CALIBRATION, "paired.csv"),
             "blend-scores": (DENSE, "blend_scores.csv"), "blend-weights": (DENSE, "blend_weights.csv"),
             "directional-transfer": (DENSE, "within_scores.csv"), "dense-calibration": (DENSE, "calibration_scores.csv"),
             "dense-settings": (DENSE, "calibration_settings.csv"), "dense-paired": (DENSE, "paired.csv"),
             "dense-history": (DENSE, "day_two_history.csv"),
             "training-strategies": (TRAINING, "comparison.csv"),
             "within-person-mixers": (RESULTS, "within_subject_mixers.csv"),
             "update-weights": (CALIBRATION, "update_paired.csv"),
             "fitted-alphas": (CALIBRATION, "update_weights.csv"),
             "returning-wearers": (CALIBRATION, "transfer_paired.csv"),
             "replay-calibration": (DIRECTIONAL, "replay_scores.csv"),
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
    parser.add_argument("--export-pages", type=Path, metavar="DIR", help="build the GitHub Pages site")
    args = parser.parse_args()
    if args.export_pages:
        from export_pages import export_pages
        with app.test_request_context("/"):
            export_pages(args.export_pages, app, index(pages=True)[0])
    else:
        app.run(host="127.0.0.1", port=args.port)
