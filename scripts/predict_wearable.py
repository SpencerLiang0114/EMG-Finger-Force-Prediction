# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Calibrate from trial 1, then predict a separate HySER trial one raw EMG packet at a time."""

import argparse
from pathlib import Path

import numpy as np

from cross_user_fir import SCORED, trial_metrics
from reproduce_random import (EMG_HZ, FINGERS, FORCE_HZ, WINDOW, force_targets, mvc_scales,
                              percent_mvc, read_volts, windowed_force)
from result_io import save_csv
from wearable_decoder import EMGStream, ForceDecoder, prefix_pairs, read_emg


def stream_trial(raw, base, calibrated):
    stream = EMGStream(len(base.electrodes))
    ends, before, after = [], [], []
    for start in range(0, len(raw), WINDOW):
        timestamps, features = stream.push(raw[start:start + WINDOW], start)
        if len(features):
            ends.append(timestamps)
            before.append(base.predict(features))
            after.append(calibrated.predict(features))
    if not ends:
        raise ValueError("Recording is shorter than the decoder's EMG history")
    return np.concatenate(ends), np.concatenate(before), np.concatenate(after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hyser/2.0.0"))
    parser.add_argument("--model", type=Path, default=Path("results/wearable/decoder.npz"))
    parser.add_argument("--subject", type=int, choices=range(1, 21), default=18)
    parser.add_argument("--session", type=int, choices=(1, 2), default=1)
    parser.add_argument("--trial", type=int, choices=range(2, 6), default=2)
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--seconds", type=int, choices=(5, 25), default=25)
    calibration.add_argument("--profile", type=Path, help="Replay an already fitted profile on the scoring trial")
    parser.add_argument("--trace", type=Path, help="Write the scored measured and predicted forces to CSV")
    parser.add_argument("--save-profile", type=Path, help="Save the personalized decoder for later inference")
    args = parser.parse_args()
    base = ForceDecoder.load(args.model)
    label = f"subject{args.subject:02d}_session{args.session}"
    directory = args.data / "random_dataset" / label
    if args.profile:
        calibrated = ForceDecoder.load(args.profile)
        if calibrated.electrodes != base.electrodes:
            parser.error("The profile and population decoder must use the same electrodes in the same order")
        description = f"profile {args.profile.name}"
        calibration_fields = dict(profile=args.profile.name)
    else:
        prefix = read_emg(directory, 1, base.electrodes, stop=args.seconds * EMG_HZ)
        force = read_volts(directory / "random_force_sample1", FORCE_HZ, len(FINGERS), stop=args.seconds * FORCE_HZ)
        _, features = EMGStream(len(base.electrodes)).push(prefix, 0)
        calibrated = base.calibrated(*prefix_pairs(features, force, args.seconds))
        description = f"{args.seconds} s calibration"
        calibration_fields = dict(calibration_s=args.seconds)

    raw = read_emg(directory, args.trial, base.electrodes)
    ends, before, after = stream_trial(raw, base, calibrated)
    # Evaluation labels and MVC are first used after all predictions have been emitted.
    observed = read_volts(directory / f"random_force_sample{args.trial}", FORCE_HZ, len(FINGERS))
    if len(raw) * FORCE_HZ != len(observed) * EMG_HZ:
        raise ValueError("EMG and evaluation force duration differ")
    scales = mvc_scales(args.data / "mvc_dataset" / label)
    targets = windowed_force(observed)
    indices = np.arange(len(targets))[SCORED]
    keep = np.isin(ends // WINDOW - 1, indices)
    if not np.array_equal(ends[keep] // WINDOW - 1, indices):
        raise ValueError("Predictions do not cover the benchmark timestamps")
    before, after = before[keep], after[keep]
    actual_v, actual_pct = targets[indices], force_targets(observed, scales)[indices]
    pre = trial_metrics(before, actual_v, actual_pct, scales)
    post = trial_metrics(after, actual_v, actual_pct, scales)
    print(f"{label}, trial {args.trial} | {description} | {len(after)} scored updates")
    print("Finger     RMSE before / after (%MVC)     MAE before / after (%MVC)")
    for i, finger in enumerate(FINGERS):
        print(f"{finger:<8}   {pre['rmse_pct_mvc'][i]:7.2f} / {post['rmse_pct_mvc'][i]:5.2f}"
              f"                 {pre['mae_pct_mvc'][i]:7.2f} / {post['mae_pct_mvc'][i]:5.2f}")
    if args.trace:
        before_pct, after_pct = percent_mvc(before, scales), percent_mvc(after, scales)
        rows = [dict(subject=args.subject, session=args.session, trial=args.trial, **calibration_fields,
                     time_s=end / EMG_HZ, finger=finger, measured_v=actual_v[j, f],
                     population_v=before[j, f], calibrated_v=after[j, f], measured_pct_mvc=actual_pct[j, f],
                     population_pct_mvc=before_pct[j, f], calibrated_pct_mvc=after_pct[j, f])
                for j, end in enumerate(ends[keep]) for f, finger in enumerate(FINGERS)]
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        save_csv(args.trace, rows)
    if args.save_profile:
        args.save_profile.parent.mkdir(parents=True, exist_ok=True)
        calibrated.save(args.save_profile)


if __name__ == "__main__":
    main()
