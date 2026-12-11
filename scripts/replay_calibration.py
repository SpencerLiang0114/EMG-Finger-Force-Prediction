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
    delta = (models["transformer_blend"] - blend).mean(axis=1)
    draws = np.random.default_rng(17).choice(delta, size=(20_000, len(delta)))
    interval = np.percentile(draws.mean(axis=1), [2.5, 97.5])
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
    participant_scores = list(zip(models["transformer_blend"].mean(axis=1), blend.mean(axis=1), delta, strict=True))
    return dict(comparison=comparison, blend=blend.mean(), directional=models["directional"].mean(),
                previous=models["transformer_blend"].mean(), fir=models["fir"].mean(),
                weight_comparisons=weight_comparisons,
                transformer=models["transfer_transformer"].mean(), gains=(models["transfer_transformer"] - blend).mean(axis=0),
                trials=len(keys) // len(FINGERS), participants=len(delta), improved=int((delta > 0).sum()),
                reduction=delta.mean(), interval=interval, participant_scores=participant_scores, trace=trace, recording=recording,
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
        scored = methods | {("5", "directional"), ("25", "directional"), ("25", "update_finger")}
        for r in csv.DictReader(stream):
            if (r["calibration_s"], r["model"]) in scored:
                by_wearer[r["session"], r["calibration_s"], int(r["subject"]), r["model"]].append(float(r["rmse_pct_mvc"]))
    with (CALIBRATION / "update_scores.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["method"] == "update_rotated":
                by_wearer[r["session"], r["calibration_s"], int(r["subject"]), r["method"]].append(float(r["rmse_pct_mvc"]))
    replay_scores = defaultdict(list)
    with (DIRECTIONAL / "replay_scores.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["protocol"] == "grouped":
                key = r["session"], r["calibration_s"], int(r["subject"])
                replay_scores[key].append((float(r["before_rmse_pct_mvc"]), float(r["rmse_pct_mvc"])))
    # Resample whole wearers, using the same draws as the directional calibration study.
    draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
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
        for seconds in ("5", "25"):
            row = update_comparisons()[session, seconds, "update_rotated"]
            changes = [np.mean(by_wearer[session, seconds, person, "update_finger"]) -
                       np.mean(by_wearer[session, seconds, person, "update_rotated"]) for person in range(1, 21)]
            day["comparisons"]["rotated_" + seconds] = dict(
                before=float(row["reference_rmse_pct_mvc"]), after=float(row["candidate_rmse_pct_mvc"]),
                reduction=-float(row["delta_points"]), interval=[-float(row["ci95_high"]), -float(row["ci95_low"])],
                improved=int(row["improved"]), wearers=changes)
            before, after = np.array([np.mean(replay_scores[session, seconds, person], axis=0)
                                      for person in range(1, 21)]).T
            reduction = before - after
            day["comparisons"]["replay_" + seconds] = dict(
                before=before.mean(), after=after.mean(), reduction=reduction.mean(),
                interval=np.percentile(reduction[draws].mean(axis=1), [2.5, 97.5]).tolist(),
                improved=int((reduction > 0).sum()), wearers=reduction.tolist())
    return days


@cache
def update_comparisons():
    with (CALIBRATION / "update_paired.csv").open() as stream:
        return {(r["session"], r["calibration_s"], r["candidate"]): r for r in csv.DictReader(stream)}


@cache
def replay_update_weights():
    # Fold 5 held out the replay participant (20). Both test days use the same learned weights.
    with (CALIBRATION / "update_weights.csv").open() as stream:
        return {(int(r["calibration_s"]), r["finger"]): float(r["update_rotated"])
                for r in csv.DictReader(stream) if r["fold"] == "5"}


@cache
def dense_results():
    scores, effects = {}, {}
    for name, data in (("summary", scores), ("paired", effects)):
        with (DENSE / f"{name}.csv").open() as stream:
            for row in csv.DictReader(stream):
                if name == "paired" and row["reference"] != "frozen":
                    continue
                group = row["protocol"] + "_" + row["session"]
                by_method = data.setdefault(group, {}).setdefault(row["calibration_s"], {})
                by_method[row["method"]] = (float(row["rmse_pct_mvc"]) if name == "summary" else
                    dict(delta=float(row["delta_points"]), low=float(row["ci_low"]), high=float(row["ci_high"]),
                         improved=int(row["improved"])))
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
                           wearable_scores=wearable_model_scores(), updates=update_comparisons(), alphas=replay_update_weights(),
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
