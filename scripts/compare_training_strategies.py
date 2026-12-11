# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Compare population and personalized Transformer fits on the 200 HySER within-person folds."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy import linalg
import torch

from compare_models import histories
from evaluate_finger_hybrid import SEED
from reproduce_random import FINGERS, HISTORY, TRIM, session_trials
from result_io import save_npz
from sequence_models import BATCH, EPOCHS, STRIDE, ForceRegressor, predict_force


BASE = Path("results/within_subject_hybrid")
OUTPUT = Path("results/within_person_transfer")
STRATEGIES = ("pooled", "balanced_mix", "pretrain_finetune")
FULL_STRATEGIES = ("pooled_full", "pretrain_finetune_full")
# Each phase matches the number and sizes of batches used for one personal fit.
N_WINDOWS = 1060
ROUND = 4 * N_WINDOWS // STRIDE
PHASE = EPOCHS * ROUND


def load_records(data, cache, keys, measured):
    features = []
    for subject in range(1, 21):
        for day in (1, 2):
            file = cache / f"features_{subject:02d}_{day}.npz"
            if not file.exists():
                x, y = session_trials(data, subject, day)
                save_npz(file, features=np.asarray(x, dtype=np.float32), targets=np.asarray(y, dtype=np.float32))
            with np.load(file) as session:
                rows = np.flatnonzero((keys[:, 0] == subject) & (keys[:, 1] == day))
                np.testing.assert_array_equal(keys[rows, 2], np.arange(1, 6))
                np.testing.assert_array_equal(session["targets"], measured[rows])
                features.append(session["features"])
    return np.concatenate(features)


def source_projection(features, subjects, excluded):
    # One common coordinate system for both phases, fitted only on the source wearers.
    # Accumulate moments in chunks to avoid a dense float64 copy of all source EMG.
    width = features.shape[-1]
    sums = np.zeros(width)
    cross = np.zeros((width, width))
    count = 0
    for person in np.unique(subjects):
        if np.isin(person, excluded):
            continue
        block = features[subjects == person].reshape(-1, width).astype(np.float64)
        sums += block.sum(axis=0)
        cross += block.T @ block
        count += len(block)
    mean = sums / count
    cov = (cross - count * np.outer(mean, mean)) / (count - 1)
    scale = np.sqrt(np.maximum(0., np.diag(cov)))
    scale[scale == 0] = 1.
    _, axes = linalg.eigh(cov / scale[:, None] / scale[None, :], subset_by_index=(width - 200, width - 1))
    projection = np.ascontiguousarray((axes[:, ::-1] / scale[:, None]).astype(np.float32))
    projected = features[:, TRIM:-TRIM] @ projection - (mean @ projection).astype(np.float32)
    return np.ascontiguousarray(projected)


def fold_trials(keys, test):
    subject, day, _ = keys[test]
    source = np.flatnonzero(keys[:, 0] != subject)
    personal = np.flatnonzero((keys[:, 0] == subject) & (keys[:, 1] == day) & (np.arange(len(keys)) != test))
    return source, personal


def spread_samples(trials, count, rng):
    """Sample every trial and spread its selected window endpoints across the full recording."""
    chunks = []
    for i, trial in enumerate(rng.permutation(trials)):
        n = count // len(trials) + int(i < count % len(trials))
        edges = np.arange(n + 1) * N_WINDOWS // n
        times = rng.integers(edges[:-1], edges[1:])
        chunks.append(trial * N_WINDOWS + times)
    return np.concatenate(chunks)


def all_windows(trials):
    return (trials[:, None] * N_WINDOWS + np.arange(N_WINDOWS)).ravel()


def personal_samples(trials, rng):
    # The personal schedule visits each labeled window three times, as in the original fit.
    return np.concatenate([rng.permutation((trials[:, None] * N_WINDOWS +
                           np.arange(epoch % STRIDE, N_WINDOWS, STRIDE)).ravel()) for epoch in range(EPOCHS)])


def mixed_schedules(source, personal, source_ids, local_ids, full):
    available = np.r_[source, personal]
    rng = np.random.default_rng(SEED)
    budget = len(source_ids) + len(local_ids)
    if full:
        # Cover all 194 trials once; match the staged arm's exact number of examples.
        first_pass = all_windows(available)
        extra = spread_samples(available, budget - len(first_pass), rng)
        return {"pooled_full": np.r_[first_pass, extra]}
    return {"pooled": spread_samples(available, budget, rng),
            "balanced_mix": np.r_[source_ids, local_ids]}


def batch_histories(tokens, ids, offsets):
    starts = (ids // N_WINDOWS) * tokens.shape[1] + ids % N_WINDOWS
    return tokens.flatten(0, 1)[starts[:, None] + offsets]


def fit_phase(model, sample_ids, tokens, targets, device, seed):
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, foreach=True)
    flat_ids = torch.as_tensor(sample_ids, dtype=torch.long, device=device)
    history_idx = torch.arange(HISTORY, device=device)
    model.train()
    for group in flat_ids.split(ROUND):
        for ids in group.split(BATCH):
            x = batch_histories(tokens, ids, history_idx)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x), targets[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
    model.eval()


def initial_model(device):
    torch.manual_seed(SEED)
    return ForceRegressor("transformer", 200).to(device)


def run_person(keys, measured, features, subject, device, full):
    tests = np.flatnonzero(keys[:, 0] == subject)
    source, _ = fold_trials(keys, tests[0])
    projected = source_projection(features, keys[:, 0], subject)
    tokens = torch.from_numpy(projected).to(device)
    observed = measured[source].reshape(-1, len(FINGERS)).astype(np.float64)
    mean, sd = observed.mean(axis=0), observed.std(axis=0, ddof=1)
    sd[sd == 0] = 1
    targets = torch.from_numpy(((measured - mean) / sd).reshape(-1, len(FINGERS)).astype(np.float32)).to(device)

    source_ids = all_windows(source) if full else spread_samples(source, PHASE, np.random.default_rng(SEED))
    strategies = FULL_STRATEGIES if full else STRATEGIES
    pretrained = initial_model(device)
    fit_phase(pretrained, np.random.default_rng(SEED).permutation(source_ids), tokens, targets, device, SEED)
    predictions = {name: [] for name in strategies}
    for test in tests:
        _, personal = fold_trials(keys, test)
        local_ids = personal_samples(personal, np.random.default_rng(SEED))
        schedules = mixed_schedules(source, personal, source_ids, local_ids, full)
        x_test = histories(projected[test], trim=0)
        for name, samples in schedules.items():
            mixed = np.random.default_rng(SEED).permutation(samples)
            model = initial_model(device)
            fit_phase(model, mixed[:len(source_ids)], tokens, targets, device, SEED)
            fit_phase(model, mixed[len(source_ids):], tokens, targets, device, SEED + 1)
            predictions[name].append(predict_force(model, mean, sd, x_test).astype(np.float32))
        model = deepcopy(pretrained)
        fit_phase(model, local_ids, tokens, targets, device, SEED + 1)
        predictions[strategies[-1]].append(predict_force(model, mean, sd, x_test).astype(np.float32))
        print(f"Finished subject {subject:02d}, session {keys[test, 1]}, trial {keys[test, 2]}", flush=True)
    return dict(keys=keys[tests], **predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    parser.add_argument("--subjects", nargs="+", type=int, choices=range(1, 21), default=range(1, 21))
    parser.add_argument("--full", action="store_true", help="Train on every source window at least once")
    parser.add_argument("--resume", action="store_true", help="Reuse completed participant predictions from this run")
    args = parser.parse_args()
    cache = args.output / "tmp-run"
    cache.mkdir(parents=True, exist_ok=True)
    with np.load(BASE / "expert_predictions.npz") as archive:
        keys, measured = archive["keys"], archive["measured"]
    expected = [(s, d, t) for s in range(1, 21) for d in (1, 2) for t in range(1, 6)]
    np.testing.assert_array_equal(keys, expected)
    features = load_records(args.data, cache, keys, measured)
    strategies = FULL_STRATEGIES if args.full else STRATEGIES
    prefix = "full_predictions" if args.full else "predictions"
    paths = {s: cache / f"{prefix}_{args.device}_{s:02d}.npz" for s in range(1, 21)}
    for subject in dict.fromkeys(args.subjects):
        path = paths[subject]
        if not args.resume or not path.exists():
            save_npz(path, **run_person(keys, measured, features, subject, args.device, args.full))
    if not all(path.exists() for path in paths.values()):
        return
    combined = {k: [] for k in ("keys", *strategies)}
    for subject, path in paths.items():
        with np.load(path) as person:
            np.testing.assert_array_equal(person["keys"], keys[keys[:, 0] == subject])
            for key in combined:
                combined[key].append(person[key])
    arrays = {k: np.concatenate(v) for k, v in combined.items()}
    save_npz(args.output / f"{prefix}.npz", **arrays, device=args.device, seed=SEED)


if __name__ == "__main__":
    main()
