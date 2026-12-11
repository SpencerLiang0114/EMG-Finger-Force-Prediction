# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "pandas==3.1.2"]
# ///
"""Compare five-finger and single-finger calibration on free movement and isolated contractions."""

import argparse
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from cross_user_fir import SCORED
from evaluate_sparse_calibration import PRIMARY_HZ, fit_pairs, sparse_pairs
from evaluate_wearable import DATA, Trial, grouped_folds, load_session
from force_signal import EMG_HZ, FINGERS, FORCE_HZ, windowed_force
from recording_io import read_volts
from reproduce_random import force_targets, metrics, mvc_scales, percent_mvc
from result_io import save_csv
from wearable_decoder import ELECTRODES, EMGStream
from wearable_experiments import RESULTS, fixed_model, frozen_settings

OUTPUT = RESULTS / "finger_protocols"
PRIMARY = "random25"
N_FINGERS = len(FINGERS)


def read_task(root, wearer, task, cue, repetition, start=0, seconds=25):
    directory = root / f"{task}_dataset" / wearer
    suffix = f"{cue}_sample{repetition}"
    raw = read_volts(directory / f"{task}_raw_{suffix}", EMG_HZ, len(ELECTRODES), names=ELECTRODES,
                     start=start * EMG_HZ, stop=(start + seconds) * EMG_HZ)
    force = read_volts(directory / f"{task}_force_{suffix}", FORCE_HZ, N_FINGERS,
                       start=start * FORCE_HZ, stop=(start + seconds) * FORCE_HZ)
    return make_trial(raw, force)


def make_trial(raw, force):
    _, x = EMGStream().push(raw, 0)
    return Trial(x, force, windowed_force(force)[SCORED])


def calibration_arms(root, wearer, trial, person):
    # Within a clip, columns always retain their anatomical identity. Each slot lists the
    # clip(s) whose actual force channel that output may observe. None keeps its population head.
    def all_outputs(pair):
        return (pair,) * N_FINGERS

    def pool(parts):
        return tuple(np.concatenate(arrays) for arrays in zip(*parts, strict=True))

    together = read_task(root, wearer, "ndof", "combination15", 1)
    arms = {PRIMARY: all_outputs(sparse_pairs(trial, 25, PRIMARY_HZ)),
            "synchronous25": all_outputs(sparse_pairs(together, 25, PRIMARY_HZ))}
    random_clips, short, long, three_second = [], [], [], []
    random_dir = root / "random_dataset" / wearer
    for i in range(N_FINGERS):
        # Reset the filter at each clip boundary in both five-clip arms.
        start = 5 * i
        raw = read_volts(random_dir / "random_raw_sample1", EMG_HZ, len(ELECTRODES), names=ELECTRODES,
                         start=start * EMG_HZ, stop=(start + 5) * EMG_HZ)
        chunk = make_trial(raw, trial.force[start * FORCE_HZ:(start + 5) * FORCE_HZ])
        random_clips.append(sparse_pairs(chunk, 5, PRIMARY_HZ))
        cue = f"finger{i + 1}"
        short.append(sparse_pairs(read_task(root, wearer, "1dof", cue, 1, 8, 5), 5, PRIMARY_HZ))
        three_second.append(sparse_pairs(read_task(root, wearer, "1dof", cue, 1, 9, 3), 3, PRIMARY_HZ))
        long.append(sparse_pairs(read_task(root, wearer, "1dof", cue, 1), 25, PRIMARY_HZ))
    arms.update(random_split25=all_outputs(pool(random_clips)),
                serial_all25=all_outputs(pool(short)), serial_target25=tuple(short),
                serial_all125=all_outputs(pool(long)), serial_target125=tuple(long),
                mixed25=all_outputs(pool([sparse_pairs(trial, 10, PRIMARY_HZ), *three_second])),
                random_target25=tuple(random_clips[(i + person - 1) % N_FINGERS] for i in range(N_FINGERS)))
    for i, finger in enumerate(FINGERS):
        arms[f"only_{finger}25"] = tuple(long[i] if j == i else None for j in range(N_FINGERS))
    return arms


def directional_profile(model, supports):
    if supports[0] is not None and all(p is supports[0] for p in supports):
        return fit_pairs(model, supports[0])
    weights, bias = model.base.weights.copy(), model.base.bias.copy()
    for i, pair in enumerate(supports):
        if pair is None:
            continue
        # The ridge objective separates by output. Only expose the measured channel to
        # the existing five-column fitter, then retain exactly its flexion/extension heads.
        x, y = pair
        observed = np.zeros((len(x), N_FINGERS))
        observed[:, i] = y[:, i]
        profile = fit_pairs(model, (x, observed))
        cols = [i, i + N_FINGERS]
        weights[:, cols] = profile.weights[:, cols]
        bias[cols] = profile.bias[cols]
    return replace(model.base, weights=weights, bias=bias)


def queries(root, wearer, trials):
    scales = mvc_scales(root / "mvc_dataset" / wearer)
    recordings = [("random", str(t), trial) for t, trial in enumerate(trials[1:], 2)]
    recordings.extend(("isolated", finger, read_task(root, wearer, "1dof", f"finger{i}", 2))
                      for i, finger in enumerate(FINGERS, 1))
    for task, trial_id, trial in recordings:
        yield task, trial_id, trial.scored_x, force_targets(trial.force, scales)[SCORED], scales


def score_rows(tag, task, trial_id, prediction, target, scales):
    rmse, _, r2 = metrics(percent_mvc(prediction, scales), target)
    for i, finger in enumerate(FINGERS):
        endpoint = "random" if task == "random" else ("isolated_active" if trial_id == finger else "isolated_other")
        yield dict(**tag, endpoint=endpoint, trial=trial_id, finger=finger, rmse_pct_mvc=rmse[i], r2=r2[i])


def summarize(scores, group, comparisons):
    """Average repeats and seeds within wearer, then bootstrap paired wearer means."""
    frame = pd.DataFrame(scores)
    keys = ["session", "endpoint", group, "subject", "finger"]
    per_finger = frame.groupby(keys).rmse_pct_mvc.mean().reset_index()
    hand = per_finger.groupby(keys[:-1]).rmse_pct_mvc.mean().reset_index().assign(finger="all")
    cells = pd.concat([per_finger, hand]).pivot(index=["session", "endpoint", "finger", "subject"],
                                               columns=group, values="rmse_pct_mvc")
    draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
    rows = []
    for (day, endpoint, finger), part in cells.groupby(level=["session", "endpoint", "finger"]):
        if list(part.index.get_level_values("subject")) != list(range(1, 21)) or part.isna().any().any():
            raise ValueError("Incomplete participant-matched scores")
        for reference, candidate in comparisons:
            a, b = (part[name].to_numpy() for name in (reference, candidate))
            delta = b - a
            low, high = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
            rows.append(dict(session=day, endpoint=endpoint, finger=finger, reference=reference, candidate=candidate,
                             reference_rmse=a.mean(), candidate_rmse=b.mean(), delta=delta.mean(),
                             ci95_low=low, ci95_high=high, improved=int((delta < 0).sum()), participants=len(a)))
    return rows


def finger_priority(scores):
    """Compare two-day free-movement errors to each finger's own zero-force reference."""
    trials = pd.DataFrame(scores).query("endpoint == 'random'")
    people = trials.groupby(["arm", "subject", "finger"]).rmse_pct_mvc.mean().unstack("finger")[list(FINGERS)]
    zero, population, fitted = (people.loc[a].to_numpy() for a in ("zero", "population", PRIMARY))
    draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
    gain = 100 * (1 - fitted.mean(axis=0) / zero.mean(axis=0))
    sampled = 100 * (1 - fitted[draws].mean(axis=1) / zero[draws].mean(axis=1))
    best = gain.argmax()
    rows = []
    for i, finger in enumerate(FINGERS):
        lo, hi = np.percentile(sampled[:, best] - sampled[:, i], [2.5, 97.5])
        rows.append(dict(finger=finger, zero_rmse=zero[:, i].mean(), population_rmse=population[:, i].mean(),
                         calibrated_rmse=fitted[:, i].mean(), reduction_vs_zero_pct=gain[i],
                         observed_leader=FINGERS[best], gap_to_leader=gain[best] - gain[i],
                         gap_ci95_low=lo, gap_ci95_high=hi))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    @cache
    def session(person, day):
        return load_session(args.data, person, day, ELECTRODES)

    scores, budgets = [], []
    for fold, split in enumerate(grouped_folds(), 1):
        train, _, test = split
        model = fixed_model([session(s, 1) for s in train], frozen_settings(fold, split))
        for s in test:
            for day in (1, 2):
                wearer = f"subject{s:02d}_session{day}"
                trials = session(s, day)
                arms = calibration_arms(args.data, wearer, trials[0], s)
                profiles = {"population": model.base, **{k: directional_profile(model, v) for k, v in arms.items()}}
                tag = dict(fold=fold, subject=s, session=day)
                for arm, support in arms.items():
                    counts = [0 if p is None else len(p[0]) for p in support]
                    budgets.append(dict(**tag, arm=arm, usable_scalar_labels=sum(counts),
                                        **dict(zip(FINGERS, counts, strict=True))))
                for task, trial_id, x, target, scales in queries(args.data, wearer, trials):
                    for arm, profile in profiles.items():
                        scores.extend(score_rows(dict(**tag, arm=arm), task, trial_id, profile.predict(x), target, scales))
                    scores.extend(score_rows(dict(**tag, arm="zero"), task, trial_id, np.zeros_like(target), target, scales))
        print(f"Scored calibration protocols for fold {fold}.", flush=True)
    comparisons = [(PRIMARY, k) for k in ("population", "zero", *arms) if k != PRIMARY]
    comparisons += [("random_split25", "serial_all25"), ("random_target25", "serial_target25"),
                    ("serial_target125", "serial_all125")]
    comparisons += [("population", f"only_{finger}25") for finger in FINGERS]
    save_csv(args.output / "protocol_scores.csv", scores)
    save_csv(args.output / "budgets.csv", budgets)
    save_csv(args.output / "protocol_paired.csv", summarize(scores, "arm", comparisons))
    save_csv(args.output / "finger_priority.csv", finger_priority(scores))


if __name__ == "__main__":
    main()
