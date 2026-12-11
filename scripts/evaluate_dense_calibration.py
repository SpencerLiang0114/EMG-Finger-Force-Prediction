# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Sparse first-time and overnight calibration of the dense Transformer–directional ridge blend."""
import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import linalg

from compare_models import histories
from compare_training_strategies import SEED, all_windows, fit_phase, initial_model, personal_samples
from cross_user_fir import SCORED, trial_metrics
from evaluate_context_models import Observations, encode_windows, fit_profile
from evaluate_directional_calibration import OPPOSITE_PENALTY, direction_penalties
from evaluate_hybrid_day_transfer import fit_output_calibration
from evaluate_sparse_calibration import scheduled_measurements
from evaluate_update_weights import UpdateCase, fit_prior, grid_curves
from evaluate_wearable import ALPHAS, grouped_folds
from force_signal import EMG_HZ, FINGERS, FORCE_HZ, HISTORY, WINDOW, windowed_force
from recording_io import read_volts
from reproduce_random import TRIM, emg_features, force_targets, mvc_scales, pca_from_training, percent_mvc
from result_io import save_csv, save_npz
from sparse_calibration import match_windows
from wearable_decoder import DENSE_ELECTRODES, pool_histories
from within_subject_mixers import directional_fits, fit_directional, scale_from_training

OUT = Path("results/directional_transfer")
BUDGETS = (5, 25)
PARAMS = {"affine": (.01, .1, 1., 10.), "branch_affine": (.01, .1, 1., 10.), "readouts": (.1, 1., 10.)}


def load_sessions(root, cache):
    sessions = {}
    for s in range(1, 21):
        for day in (1, 2):
            path = cache / f"session_{s:02d}_{day}.npz"
            if not path.exists():
                label = f"subject{s:02d}_session{day}"
                folder = root / "random_dataset" / label
                x, volts = [], []
                for t in range(1, 6):
                    emg = read_volts(folder / f"random_preprocess_sample{t}", EMG_HZ, 256, names=DENSE_ELECTRODES)
                    x.append(emg_features(emg).astype(np.float32))
                    volts.append(read_volts(folder / f"random_force_sample{t}", FORCE_HZ, 5))
                save_npz(path, x=x, raw=volts, mvc=mvc_scales(root / "mvc_dataset" / label))
            with np.load(path) as a:
                x, raw, mvc = a["x"], a["raw"], a["mvc"]
            target = np.stack([windowed_force(v)[SCORED] for v in raw])
            sessions[s, day] = (x, raw, mvc, target)
    return sessions


def population(sessions, donors, validation, device):
    xs = [x for s in donors for x in sessions[s, 1][0]]
    y = [v for s in donors for v in sessions[s, 1][3]]
    mean, scale, axes = pca_from_training([x.astype(float) for x in xs])
    projection = np.ascontiguousarray((axes / scale[:, None]).astype(np.float32))
    center = (mean @ projection).astype(np.float32)
    tokens = np.stack([x[TRIM:-TRIM] @ projection - center for x in xs])
    ym, ys = scale_from_training(np.concatenate(y))
    net = initial_model(device)
    ids = np.random.default_rng(SEED).permutation(all_windows(np.arange(len(xs))))
    fit_phase(net, ids, torch.from_numpy(tokens).to(device), torch.tensor(
        (np.concatenate(y)-ym)/ys, dtype=torch.float32, device=device), device, SEED)
    bands = [pool_histories(histories(x[:, :256])).astype(float) for x in xs]
    # Choose the population ridge penalty using voltage RMSE on day-one validation trials.
    vx = np.concatenate([pool_histories(histories(x[:, :256])) for s in validation for x in sessions[s, 1][0]])
    vy = np.concatenate([v for s in validation for v in sessions[s, 1][3]])
    candidates = list(directional_fits(bands, y, list(range(len(xs))), ALPHAS))
    errors = [np.sqrt(((m.predict(vx)-vy)**2).reshape(-1, 1060, 5).mean(axis=1)).mean() for m in candidates]
    best = int(np.argmin(errors))
    return net, candidates[best], projection, center, ym, ys, ALPHAS[best]


def personal(base, session, device):
    net, _, projection, center, ym, ys, _ = base
    xs, _, _, targets = session
    tokens = xs[:, TRIM:-TRIM] @ projection - center
    net = deepcopy(net)
    fit_phase(net, personal_samples(np.arange(5), np.random.default_rng(SEED)), torch.from_numpy(tokens).to(device),
              torch.tensor((np.concatenate(targets)-ym)/ys, dtype=torch.float32, device=device), device, SEED+1)
    alpha, ridge = fit_directional([pool_histories(histories(x[:, :256])).astype(float) for x in xs], targets)
    return net, ridge, projection, center, ym, ys, alpha


@dataclass
class Case:
    initial: np.ndarray
    measured: np.ndarray
    target_v: np.ndarray
    mvc: np.ndarray
    bands: np.ndarray
    heads: np.ndarray
    states: np.ndarray
    neural: np.ndarray
    ridge: object
    ys: np.ndarray
    pairs: dict


def make_case(model, session):
    net, ridge, projection, center, ym, ys, _ = model
    xs, raw, mvc, target_v = session
    bands, heads, states, neural, pairs = [], [], [], [], {}
    for t, x in enumerate(xs):
        b = pool_histories(histories(x[:, :256], trim=0)).astype(float)
        h, n = encode_windows(net, histories(x @ projection - center, trim=0), ym, ys)
        # Keep unclipped directional outputs for fitting the residual linear readouts.
        z = (b-ridge.mean)/ridge.scale
        raw_heads = z @ ridge.weights + ridge.bias
        for seconds in BUDGETS:
            ends = (np.arange(len(b))+HISTORY)*WINDOW
            ids, v = match_windows(ends, np.arange(len(b)), *scheduled_measurements(raw[t], seconds, 5))
            pairs[t, seconds] = (z[ids], raw_heads[ids], h[ids], n[ids], v)
        sl = slice(TRIM, -TRIM)
        bands.append(z[sl].astype(np.float32))
        heads.append(raw_heads[sl])
        states.append(h[sl])
        neural.append(n[sl])
    heads, neural = np.stack(heads), np.stack(neural)
    return Case((signed(heads)+neural)/2, np.stack([force_targets(v, mvc)[SCORED] for v in raw]),
                target_v, mvc, np.stack(bands), heads, np.stack(states), neural, ridge, ys, pairs)


def signed(heads):
    flex, ext = np.split(np.maximum(heads, 0), 2, axis=-1)
    return ext-flex


def corrected(case, trial, seconds, method, strength):
    z, heads, h, n, v = case.pairs[trial, seconds]
    if method in ("affine", "branch_affine"):
        branches = np.stack((signed(heads), n), axis=-1)/2
        coef = fit_output_calibration(branches, v, case.ys, method, strength)
        return (signed(case.heads)*coef[:, 0] + case.neural*coef[:, 1])/2 + coef[:, 2]
    if method != "readouts":
        raise ValueError(method)
    # Dual ridge is exact and only solves a 22 x 22 or 122 x 122 system per direction.
    design = np.column_stack((z, np.ones(len(z))))
    residual = case.ridge.targets(v) - heads
    outputs = []
    for i, mask in enumerate(direction_penalties(DENSE_ELECTRODES, OPPOSITE_PENALTY)):
        weighted = design / mask
        part = slice(5*i, 5*i+5)
        dual = linalg.solve(weighted@design.T + len(v)*strength*np.eye(len(v)), residual[:, part], assume_a="pos")
        delta = weighted.T @ dual
        outputs.append(case.heads[..., part] + case.bands @ delta[:-1] + delta[-1])
    w, b = fit_profile("head", Observations(h, n, v), case.ys, len(v)*strength)
    return (signed(np.concatenate(outputs, axis=-1)) + case.neural + (case.states @ w+b)*case.ys)/2


def calibration_cases(cases, seconds, method, penalty, rotate):
    result = []
    for c in cases:
        for t in range(5 if rotate else 1):
            query = np.arange(5) != t
            prediction = corrected(c, t, seconds, method, penalty)
            result.append(UpdateCase(c.initial[query], (prediction-c.initial)[query], c.measured[query], c.mvc, ()))
    return result


def select(cases, seconds):
    settings = {}
    for method, strengths in PARAMS.items():
        errors = []
        for strength in strengths:
            records = calibration_cases(cases, seconds, method, strength, False)
            errors.append(np.mean([r.rmse(1.) for r in records]))
        settings[method] = (strengths[int(np.argmin(errors))], np.ones(5))
    strength, _ = settings["readouts"]
    # Previous wearable studies used a coarse grid on trial 1 or a continuous fit with rotation.
    cases1 = calibration_cases(cases, seconds, "readouts", strength, False)
    coarse = np.arange(5) / 4
    losses = np.asarray([[c.rmse(a).mean(axis=0) for a in coarse] for c in cases1]).mean(axis=0)
    settings["grid"] = strength, coarse[losses.argmin(axis=0)]
    rotated = calibration_cases(cases, seconds, "readouts", strength, True)
    settings["rotated"] = strength, fit_prior(rotated, grid_curves(rotated))
    def loss(item):
        method, (strength, alpha) = item
        records = calibration_cases(cases, seconds, method if method in PARAMS else "readouts", strength, False)
        return np.mean([r.rmse(alpha) for r in records])
    winner = min(settings.items(), key=loss)[0]
    return settings, winner


def score_case(c, fold, protocol, s, day, settings, winners, rows, traces):
    for seconds in (0, *BUDGETS):
        methods = settings[seconds] if seconds else {"frozen": (0., np.zeros(5))}
        for method, (strength, alpha) in methods.items():
            pred = c.initial
            if seconds:
                updated = corrected(c, 0, seconds, method if method in PARAMS else "readouts", strength)
                pred = pred + alpha*(updated-pred)
            for t in range(1, 5):
                metrics = trial_metrics(pred[t], c.target_v[t], c.measured[t], c.mvc)
                for j, finger in enumerate(FINGERS):
                    rows.append(dict(protocol=protocol, subject=s, session=day, test_trial=t+1, fold=fold,
                                     calibration_s=seconds, pairs=len(c.pairs[0,seconds][-1]) if seconds else 0,
                                     method=method, selected=int(not seconds or method == winners[seconds]),
                                     finger=finger, n_windows=len(pred[t]), **{k:v[j] for k,v in metrics.items()}))
            if s == 20:
                prefix = f"{protocol}_{day}"
                traces[prefix+"_measured"] = c.measured[4]
                traces[f"{prefix}_{seconds}_{method}"] = percent_mvc(pred[4], c.mvc)
                if seconds and method == winners[seconds]:
                    traces[f"{prefix}_{seconds}_selected"] = percent_mvc(pred[4], c.mvc)
                    traces[f"{prefix}_{seconds}_method"] = method


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cache = OUT / "tmp-run"
    cache.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions(args.data, cache)
    rows, selections, traces = [], [], {}
    for fold, (train, valid, test) in enumerate(grouped_folds(), 1):
        base = population(sessions, train, valid, args.device)
        print(f"Pretrained fold {fold}", flush=True)
        for protocol in ("first_time", "returning"):
            def build(s, day):
                model = personal(base, sessions[s,1], args.device) if protocol == "returning" else base
                return make_case(model, sessions[s,day])
            dev = [build(s, 2 if protocol == "returning" else 1) for s in valid]
            settings, winners = {}, {}
            for sec in BUDGETS:
                settings[sec], winners[sec] = select(dev, sec)
                for method, (penalty, alpha) in settings[sec].items():
                    for j, finger in enumerate(FINGERS):
                        selections.append(dict(protocol=protocol, fold=fold, calibration_s=sec, method=method,
                                               finger=finger, penalty=penalty, alpha=alpha[j],
                                               selected=int(method==winners[sec]), population_ridge_alpha=base[-1],
                                               donors=" ".join(map(str,train)), validation=" ".join(map(str,valid)),
                                               test=" ".join(map(str,test))))
            del dev
            for s in test:
                for day in ((1,2) if protocol=="first_time" else (2,)):
                    c = build(s, day)
                    score_case(c, fold, protocol, s, day, settings, winners, rows, traces)
            print(f"Scored {protocol} fold {fold}", flush=True)
    save_csv(OUT/"calibration_scores.csv", rows)
    save_csv(OUT/"calibration_settings.csv", selections)
    save_npz(OUT/"calibration_replay.npz", subject=20, trial=5, fingers=FINGERS,
             time_s=(TRIM + HISTORY + np.arange(1060))*WINDOW/EMG_HZ, **traces)


if __name__ == "__main__":
    main()
