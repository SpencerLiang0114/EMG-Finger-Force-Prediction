# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Compare frozen-encoder head and affine calibration at three causal EMG context lengths."""

import argparse
import csv
from collections import defaultdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import torch

from compare_models import SEEDS, benchmark_cpu, held_out_trials, project, read_split, scored_histories
from cross_user_fir import BUDGETS, PENALTIES, SCORED, TEST, VALIDATION, fit_affine, metrics
from reproduce_random import EMG_HZ, FINGERS, WINDOW, force_targets, mvc_scales, percent_mvc
from sequence_models import BATCH, predict_force
from train_context_models import CONTEXTS, MODEL_DIR, NETWORKS, load_model


METRICS = tuple(f"{metric}_{unit}" for unit in ("v", "pct_mvc") for metric in ("rmse", "mae", "r2"))


class Observations(NamedTuple):
    states: np.ndarray
    base: np.ndarray
    actual: np.ndarray


@torch.inference_mode()
def encode_windows(model, windows, mean, sd):
    states, outputs = [], []
    device = model.input_projection.weight.device
    for start in range(0, len(windows), BATCH):
        batch = torch.from_numpy(windows[start:start + BATCH].astype(np.float32)).to(device)
        hidden = model.encode(batch)
        states.append(hidden.cpu().numpy())
        outputs.append(model.head[1](hidden).cpu().numpy())
    return np.concatenate(states).astype(np.float64), np.concatenate(outputs) * sd + mean


def encode_split(inputs, model, mean, sd):
    data = {}
    for subject, (calibration, targets, trials) in inputs.items():
        states, base = encode_windows(model, calibration, mean, sd)
        prefixes = {s: Observations(states[:len(y)], base[:len(y)], y) for s, y in targets.items()}
        scored = {t: Observations(*encode_windows(model, x, mean, sd), y) for t, (x, y, _) in trials.items()}
        data[subject] = (prefixes, scored)
    return data


def fit_profile(method, prefix, sd, penalty):
    if method == "affine":
        return fit_affine(prefix.base, prefix.actual, sd, penalty)
    if method != "head":
        raise ValueError(f"Unknown calibration method {method}")
    # Delta around the pretrained final linear weights and bias, in standardized target units.
    design = np.column_stack((prefix.states, np.ones(len(prefix.base))))
    residual = (prefix.actual - prefix.base) / sd
    delta = np.linalg.solve(design.T @ design + penalty * np.eye(design.shape[1]), design.T @ residual)
    return delta[:-1], delta[-1]


def apply_profile(method, trial, params, sd):
    weights, bias = params
    if method == "affine":
        return trial.base * weights + bias
    return trial.base + (trial.states @ weights + bias) * sd


def validation_error(data, method, sd, penalty):
    errors = []
    for prefixes, trials in data.values():
        for prefix in prefixes.values():
            if not len(prefix.actual):
                continue
            params = fit_profile(method, prefix, sd, penalty)
            for trial in trials.values():
                predicted = apply_profile(method, trial, params, sd)
                errors.append(np.sqrt(np.mean((predicted - trial.actual)**2, axis=0)))
    return float(np.mean(errors))


def save_csv(path, rows):
    with TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / path.name
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(path)


def score_fit(data, targets, sd, penalties, metadata):
    for subject, (prefixes, trials) in data.items():
        scales, measured = targets[subject]
        for method in ("zero", "affine", "head"):
            for seconds in ((0,) if method == "zero" else BUDGETS):
                count = len(prefixes[seconds].actual) if seconds else 0
                available = count > 0 or seconds == 0
                penalty = penalties.get(method, "")
                params = fit_profile(method, prefixes[seconds], sd, penalty) if count else None
                for t, trial in trials.items():
                    values = {}
                    if available:
                        predicted = apply_profile(method, trial, params, sd) if count else trial.base
                        for unit, estimate, actual in (("v", predicted, trial.actual),
                                                       ("pct_mvc", percent_mvc(predicted, scales), measured[t])):
                            for key, vector in zip(("rmse", "mae", "r2"), metrics(estimate, actual), strict=True):
                                values[f"{key}_{unit}"] = vector
                    for i, finger in enumerate(FINGERS):
                        row = dict(**metadata, subject=subject, session=1, test_trial=t, finger=finger,
                                   calibration=method, calibration_s=seconds, calibration_windows=count,
                                   available=available, test_windows=len(trial.base), penalty=penalty if count else "")
                        row.update({key: values[key][i] if available else "" for key in METRICS})
                        yield row


def summarize_participants(rows):
    conditions = ("split", "model", "context", "calibration", "calibration_s")
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in conditions), r["subject"]].append(r)
    people = {}
    for key, group in groups.items():
        first = group[0]
        row = {k: first[k] for k in (*conditions, "subject", "calibration_windows", "available")}
        row.update({k: np.mean([r[k] for r in group]) if row["available"] else "" for k in METRICS})
        people[key] = row
    summaries = defaultdict(list)
    for (condition, subject), row in people.items():
        base = people[(*condition[:3], "zero", 0), subject]
        for metric, reduction in (("rmse_v", "voltage_rmse_reduction_pct"),
                                  ("rmse_pct_mvc", "mvc_rmse_reduction_pct")):
            row[reduction] = 100 * (1 - row[metric] / base[metric]) if row["available"] and base[metric] else ""
        summaries[condition].append(row)
    result = []
    for group in summaries.values():
        overall = dict(group[0], subject="mean")
        for k in (*METRICS, "voltage_rmse_reduction_pct", "mvc_rmse_reduction_pct"):
            overall[k] = np.mean([r[k] for r in group]) if all(r[k] != "" for r in group) else ""
        result.extend([*group, overall])
    return result


def save_replay(directory, choice, data, targets, sd, penalties, seconds, stem):
    # Both examples use the same first held-out participant, first scoring trial and first seed.
    name, context, method = choice
    subject, t = TEST.start, 2
    prefixes, trials = data[subject]
    params = fit_profile(method, prefixes[seconds], sd, penalties[method])
    coefficients = (dict(gain=params[0], offset_v=params[1]) if method == "affine" else
                    dict(delta_weight=params[0], delta_bias=params[1]))
    profile = directory / f"{stem}_profile.npz"
    with TemporaryDirectory(dir=directory) as staging:
        pending = Path(staging) / profile.name
        np.savez(pending, model=name, context=context, seed=SEEDS[0], method=method, subject=subject,
                 session=1, calibration_trial=1, calibration_s=seconds, calibration_windows=len(prefixes[seconds].actual),
                 penalty=penalties[method], **coefficients)
        pending.replace(profile)
    trial = trials[t]
    calibrated = apply_profile(method, trial, params, sd)
    scales, measured = targets[subject]
    base_pct, calibrated_pct = percent_mvc(trial.base, scales), percent_mvc(calibrated, scales)
    rows = []
    for j in range(len(trial.base)):
        for i, finger in enumerate(FINGERS):
            rows.append(dict(subject=subject, session=1, trial=t, model=name, seed=SEEDS[0],
                             context=context, calibration=method, calibration_s=seconds,
                             time_s=(SCORED.start + j + 1) * WINDOW / EMG_HZ, finger=finger,
                             measured_v=trial.actual[j, i], zero_v=trial.base[j, i], calibrated_v=calibrated[j, i],
                             measured_pct_mvc=measured[t][j, i], zero_pct_mvc=base_pct[j, i],
                             calibrated_pct_mvc=calibrated_pct[j, i]))
    save_csv(directory / f"{stem}_predictions.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--models", type=Path, default=MODEL_DIR)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    with np.load(args.models / "preprocessing.npz") as saved:
        pca = tuple(saved[k] for k in ("feature_mean", "feature_sd", "axes"))
        mean, sd = saved["target_mean"], saved["target_sd"]

    rows, selections, penalties = [], [], {}
    selected = {}
    replay = None
    for split, subjects in (("validation", VALIDATION), ("test", TEST)):
        print(f"Loading {split} subjects.", flush=True)
        projected = project(read_split(args.data, subjects), pca)
        targets = {}
        for subject in subjects:
            scales = mvc_scales(args.data / "mvc_dataset" / f"subject{subject:02d}_session1")
            targets[subject] = scales, {t: force_targets(projected[subject, t][1], scales)[SCORED]
                                        for t in range(2, 6)}
        for context in CONTEXTS:
            inputs = held_out_trials(projected, subjects, context)
            for name in NETWORKS:
                for seed in SEEDS:
                    key = (name, context, seed)
                    model, epoch, score = load_model(args.models, *key, device)
                    data = encode_split(inputs, model, mean, sd)
                    if split == "validation":
                        penalties[key] = {m: min(PENALTIES, key=lambda p: validation_error(data, m, sd, p))
                                          for m in ("affine", "head")}
                        selections.append(dict(model=name, context=context, seed=seed, epoch=epoch,
                                               validation_rmse_v=score, affine_penalty=penalties[key]["affine"],
                                               head_penalty=penalties[key]["head"]))
                    metadata = dict(model=name, context=context, seed=seed, epoch=epoch, split=split)
                    rows.extend(score_fit(data, targets, sd, penalties[key], metadata))
                    if split == "test" and seed == SEEDS[0]:
                        if (name, context) == replay[:2]:
                            save_replay(args.output, replay, data, targets, sd, penalties[key], 5, "replay")
                        if name == "mamba" and context == selected[name]:
                            save_replay(args.output, (name, context, "head"), data, targets, sd,
                                        penalties[key], 25, "replay_25s")
            print(f"Scored {split}, {context} tokens.", flush=True)
        if split == "validation":
            selected = {name: min(CONTEXTS, key=lambda c: np.mean([r["validation_rmse_v"] for r in selections
                                                                   if r["model"] == name and r["context"] == c]))
                        for name in NETWORKS}
            candidates = [(name, selected[name], m) for name in NETWORKS for m in ("affine", "head")]
            replay = min(candidates, key=lambda k: np.mean([r["rmse_v"] for r in rows if r["calibration_s"] == 5
                                                            and (r["model"], r["context"], r["calibration"]) == k]))
            for record in selections:
                record["selected_context"] = record["context"] == selected[record["model"]]
                record["replay_method"] = replay[2] if (record["model"], record["context"]) == replay[:2] else ""
            save_csv(args.output / "context_selection.csv", selections)
            print(f"Locked contexts {selected} and neural replay {replay} before loading test subjects.", flush=True)

    save_csv(args.output / "context_calibration.csv", rows)
    save_csv(args.output / "context_summary.csv", summarize_participants(rows))
    timings = []
    for context in CONTEXTS:
        windows = scored_histories(projected[TEST.start, 2][0], context)
        predictors = {}
        for name in NETWORKS:
            model, _, _ = load_model(args.models, name, context, SEEDS[0], "cpu")
            predictors[name] = partial(predict_force, model, mean, sd)
        for operation, result in benchmark_cpu(args.data, pca, windows, predictors).items():
            timings.append(dict(context=context, operation=operation, warmup=20, timed=200, **result))
    save_csv(args.output / "context_latency.csv", timings)
    print(f"Saved {len(rows)} trial/finger scores and the held-out replay.", flush=True)


if __name__ == "__main__":
    main()
