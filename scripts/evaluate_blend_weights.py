# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Cross-fit convex blend weights for the pretrained Transformer and directional ridge."""
import argparse
import csv
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
import torch

from compare_models import histories
from compare_training_strategies import (
    BASE, OUTPUT, SEED, all_windows, fit_phase, fold_trials, initial_model, load_records,
    personal_samples, source_projection,
)
from reproduce_random import FINGERS, metrics
from result_io import save_csv, save_npz
from sequence_models import predict_force

OUT = Path("results/directional_transfer")


def inner_transformer(features, measured, keys, excluded, device):
    """Predict the five excluded wearers' trials without using any of them for pretraining."""
    mask = np.isin(keys[:, 0], excluded)
    source = np.flatnonzero(~mask)
    projected = source_projection(features, keys[:, 0], excluded)
    tokens = torch.from_numpy(projected).to(device)
    y = measured[source].reshape(-1, len(FINGERS)).astype(float)
    mean, sd = y.mean(axis=0), y.std(axis=0, ddof=1)
    sd[sd == 0] = 1.
    targets = torch.tensor(((measured - mean) / sd).reshape(-1, len(FINGERS)),
                           device=device, dtype=torch.float32)
    base = initial_model(device)
    ids = np.random.default_rng(SEED).permutation(all_windows(source))
    fit_phase(base, ids, tokens, targets, device, SEED)
    predictions = []
    for trial in np.flatnonzero(mask):
        _, personal = fold_trials(keys, trial)
        model = deepcopy(base)
        fit_phase(model, personal_samples(personal, np.random.default_rng(SEED)),
                  tokens, targets, device, SEED + 1)
        pred = predict_force(model, mean, sd, histories(projected[trial], trim=0))
        predictions.append(pred.astype(np.float32))
    return np.stack(predictions)


def fit_weights(ridge, neural, measured):
    """Minimize mean trial–finger RMSE, including exact boundary solutions."""
    diff = neural.astype(float) - ridge
    error = ridge.astype(float) - measured
    a = (diff**2).mean(axis=1)
    b = (diff * error).mean(axis=1)
    c = (error**2).mean(axis=1)

    def fit(cols):
        def loss(w):
            return np.sqrt(np.maximum(0., (a[:, cols] * w + 2 * b[:, cols]) * w + c[:, cols])).mean()
        optimum = minimize_scalar(loss, bounds=(0., 1.), method="bounded").x
        return min((0.5, 0., 1., optimum), key=loss)
    return {"learned_shared": np.full(len(FINGERS), fit(slice(None))),
            "learned_finger": np.array([fit(i) for i in range(len(FINGERS))])}


def evaluate(keys, measured, ridge, neural, validation):
    rows, weights = [], []
    for subject in np.unique(keys[:, 0]):
        group = (subject - 1) // 5
        test = keys[:, 0] == subject
        valid = ((keys[:, 0] - 1) // 5 == group) & ~test
        donors = " ".join(map(str, np.unique(keys[valid, 0])))
        learned = fit_weights(ridge[valid], validation[valid], measured[valid])
        for method, w in learned.items():
            for finger, value in zip(FINGERS, w, strict=True):
                weights.append(dict(subject=subject, model=method, finger=finger,
                                    transformer_weight=value, validation_wearers=donors))
        for method, w in {"transfer_blend": np.full(len(FINGERS), .5), **learned}.items():
            for i in np.flatnonzero(test):
                pred = (1 - w) * ridge[i] + w * neural[i]
                rmse, mae, r2 = metrics(pred, measured[i])
                for f, finger in enumerate(FINGERS):
                    rows.append(dict(subject=subject, session=keys[i, 1], test_trial=keys[i, 2],
                                     model=method, finger=finger, n_windows=len(pred),
                                     rmse_pct_mvc=rmse[f], mae_pct_mvc=mae[f], r2=r2[f]))
    return rows, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--resume", action="store_true", help="Reuse inner predictions from this run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cache = OUT / "tmp-weights"
    cache.mkdir(parents=True, exist_ok=True)
    with (np.load(BASE / "expert_predictions.npz") as a, np.load(OUT / "within_ridge.npz") as r,
          np.load(OUTPUT / "full_predictions.npz") as n):
        keys, measured = a["keys"], a["measured"]
        np.testing.assert_array_equal(keys, list(product(range(1, 21), (1, 2), range(1, 6))))
        for other in (r, n):
            np.testing.assert_array_equal(keys, other["keys"])
        for other in (a, r):
            np.testing.assert_array_equal(other["fingers"], FINGERS)
        ridge, neural = r["ridge"], n["pretrain_finetune_full"]
        assert int(n["seed"]) == SEED
    validation = np.empty_like(neural)
    features = None
    for start in range(1, 21, 5):
        group = np.arange(start, start + 5)
        mask = np.isin(keys[:, 0], group)
        path = cache / f"validation_{args.device}_{start}.npz"
        if not args.resume or not path.exists():
            if features is None:
                features = load_records(args.data, cache, keys, measured)
            pred = inner_transformer(features, measured, keys, group, args.device)
            save_npz(path, keys=keys[mask], prediction=pred)
        with np.load(path) as a:
            np.testing.assert_array_equal(a["keys"], keys[mask])
            validation[mask] = a["prediction"]
        print(f"Completed validation wearers {start}–{start + 4}", flush=True)
    assert all(a.shape == (200, 1060, 5) and np.isfinite(a).all() for a in (ridge, neural, validation, measured))
    rows, weights = evaluate(keys, measured, ridge, neural, validation)
    with (OUT / "within_scores.csv").open() as stream:
        reference = {(int(r["subject"]), int(r["session"]), int(r["test_trial"]), r["finger"]): float(r["rmse_pct_mvc"])
                     for r in csv.DictReader(stream) if r["model"] == "transfer_blend"}
    fixed = [r for r in rows if r["model"] == "transfer_blend"]
    np.testing.assert_allclose([r["rmse_pct_mvc"] for r in fixed],
                               [reference[r["subject"], r["session"], r["test_trial"], r["finger"]] for r in fixed],
                               rtol=0, atol=2e-6)
    save_csv(OUT / "blend_scores.csv", rows)
    save_csv(OUT / "blend_weights.csv", weights)
    draws = np.random.default_rng(SEED).integers(20, size=(20000, 20))
    paired = []
    for method in ("learned_shared", "learned_finger"):
        def means(records):
            return np.array([np.mean([r["rmse_pct_mvc"] for r in records if r["subject"] == s]) for s in range(1, 21)])
        baseline, candidate = means(fixed), means([r for r in rows if r["model"] == method])
        reduction = baseline - candidate
        lo, hi = np.percentile(reduction[draws].mean(axis=1), [2.5, 97.5])
        paired.append(dict(model=method, fixed_rmse=baseline.mean(), learned_rmse=candidate.mean(),
                           reduction=reduction.mean(), ci_low=lo, ci_high=hi, improved=int((reduction > 0).sum())))
        print(paired[-1], flush=True)
    save_csv(OUT / "blend_paired.csv", paired)


if __name__ == "__main__":
    main()
