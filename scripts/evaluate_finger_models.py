# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "pandas==3.1.2", "torch==2.8.0"]
# ///
"""Train a shared nonlinear EMG encoder and five independent encoders on identical examples."""

import argparse
from functools import cache
from pathlib import Path

import numpy as np
from scipy import linalg
import torch
from torch import nn

from evaluate_finger_protocols import OUTPUT, PRIMARY, calibration_arms, queries, score_rows, summarize
from evaluate_sparse_calibration import PRIMARY_HZ, sparse_pairs
from evaluate_wearable import DATA, grouped_folds, load_session
from force_signal import FINGERS
from result_io import save_csv
from wearable_decoder import ELECTRODES

# Matched width per finger, plus specialists with approximately the shared model's total parameters.
FAMILIES = {"shared32": (1, 32), "independent32": (5, 32), "independent7": (5, 7)}
SEEDS = (17, 29, 43)
PENALTIES = (1., 10., 100., 1000.)
ARMS = ("population", PRIMARY, "serial_all25", "serial_target125")


def train_encoders(x, y, groups, width, seed):
    torch.manual_seed(seed)
    outputs = y.shape[1] // groups
    nets = nn.ModuleList([nn.Sequential(nn.Linear(x.shape[1], width), nn.Tanh(), nn.Linear(width, outputs))
                          for _ in range(groups)])
    optimizer = torch.optim.AdamW(nets.parameters(), lr=0.002)
    # Keep batches identical across families. Rotate through overlapping windows as in the wearable CNN.
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(20):
        ids = torch.arange(epoch % 5, len(x), 5)
        for batch in ids[torch.randperm(len(ids), generator=generator)].split(256):
            inputs = x[batch]
            prediction = torch.cat([net(inputs) for net in nets], dim=1)
            loss = (prediction - y[batch]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return nets.eval()


@torch.inference_mode()
def encode(nets, x, mean, scale):
    inputs = torch.from_numpy(((x - mean) / scale).astype(np.float32))
    hidden = [net[1](net[0](inputs)) for net in nets]
    outputs = torch.cat([net[2](h) for net, h in zip(nets, hidden, strict=True)], dim=1).numpy()
    design = [np.column_stack((h.numpy(), np.ones(len(h)))) for h in hidden]
    return (design * len(FINGERS) if len(design) == 1 else design), outputs


def corrections(encode_features, support, target_mean, target_sd, penalties):
    # Fit just the output's linear readout. The five independent encoders never see other force labels.
    previous, encoded = None, None
    changes = []
    for f, (pair, penalty) in enumerate(zip(support, penalties, strict=True)):
        if pair is not previous:
            encoded = encode_features(pair[0])
            previous = pair
        design, prediction = encoded
        z = design[f]
        residual = (pair[1][:, f] - target_mean[f]) / target_sd[f] - prediction[:, f]
        gram = z.T @ z
        gram.flat[::len(gram) + 1] += penalty
        changes.append(linalg.solve(gram, z.T @ residual, assume_a="pos"))
    return changes


def estimate(encoded, changes, target_mean, target_sd):
    design, output = encoded
    if changes is not None:
        output = output + np.column_stack([z @ w for z, w in zip(design, changes, strict=True)])
    return output * target_sd + target_mean


def choose_penalties(encode_features, validation, target_mean, target_sd):
    errors = []
    for trials in validation:
        pair = sparse_pairs(trials[0], 25, PRIMARY_HZ)
        queries = [encode_features(trial.scored_x) for trial in trials[1:]]
        by_penalty = []
        for penalty in PENALTIES:
            change = corrections(encode_features, [pair] * len(FINGERS), target_mean, target_sd, [penalty] * len(FINGERS))
            by_penalty.append(np.mean([np.sqrt(np.mean((estimate(q, change, target_mean, target_sd) - t.scored_v)**2, axis=0))
                                       for t, q in zip(trials[1:], queries, strict=True)], axis=0))
        errors.append(by_penalty)
    return np.asarray(PENALTIES)[np.argmin(np.mean(errors, axis=0), axis=0)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    @cache
    def session(s, day):
        return load_session(args.data, s, day, ELECTRODES)

    scores, selected = [], []
    for fold, (train, valid, test) in enumerate(grouped_folds(), 1):
        trials = [t for s in train for t in session(s, 1)]
        x, y = (np.concatenate([getattr(t, field) for t in trials]) for field in ("scored_x", "scored_v"))
        mean, scale = x.mean(axis=0), x.std(axis=0)
        target_mean, target_sd = y.mean(axis=0), y.std(axis=0)
        scale[scale == 0] = target_sd[target_sd == 0] = 1.
        x = torch.from_numpy(((x - mean) / scale).astype(np.float32))
        y = torch.from_numpy(((y - target_mean) / target_sd).astype(np.float32))
        validation = [session(s, 1) for s in valid]
        cases = {}
        for s in test:
            for day in (1, 2):
                wearer = f"subject{s:02d}_session{day}"
                recordings = session(s, day)
                arms = calibration_arms(args.data, wearer, recordings[0], s)
                cases[s, day] = ({a: arms[a] for a in ARMS if a != "population"},
                                 list(queries(args.data, wearer, recordings)))
        for name, (groups, width) in FAMILIES.items():
            for seed in SEEDS:
                net = train_encoders(x, y, groups, width, seed)

                def encode_features(features):
                    return encode(net, features, mean, scale)

                penalties = choose_penalties(encode_features, validation, target_mean, target_sd)
                tag = dict(fold=fold, model=name, seed=seed)
                selected.append(dict(**tag, parameters=sum(p.numel() for p in net.parameters()),
                                     train=" ".join(map(str, train)), validation=" ".join(map(str, valid)),
                                     test=" ".join(map(str, test)), **dict(zip(FINGERS, penalties, strict=True))))
                for (s, day), (arms, test_queries) in cases.items():
                    changes = {"population": None, **{a: corrections(encode_features, pairs, target_mean, target_sd, penalties)
                                                      for a, pairs in arms.items()}}
                    for task, trial_id, features, target, scales in test_queries:
                        q = encode_features(features)
                        for arm, delta in changes.items():
                            pred = estimate(q, delta, target_mean, target_sd)
                            scores.extend(score_rows(dict(**tag, subject=s, session=day, arm=arm),
                                                     task, trial_id, pred, target, scales))
            print(f"Scored {name}, three seeds, fold {fold}.", flush=True)
    save_csv(args.output / "model_selections.csv", selected)
    save_csv(args.output / "model_scores.csv", scores)
    contrasts = [("shared32", name) for name in FAMILIES if name != "shared32"]
    paired = [dict(arm=a, **r) for a in ARMS for r in
              summarize([row for row in scores if row["arm"] == a], "model", contrasts)]
    save_csv(args.output / "model_paired.csv", paired)


if __name__ == "__main__":
    main()
