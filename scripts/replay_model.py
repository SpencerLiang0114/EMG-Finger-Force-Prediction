"""Fit calibration profiles and replay the held-out EMG recording."""
from dataclasses import replace
from functools import cache
from io import StringIO
from pathlib import Path

import numpy as np

from force_signal import EMG_HZ, WINDOW
from recording_io import parse_measurements
from reproduce_random import percent_mvc
from sparse_calibration import CalibrationModel, match_windows


RESULTS = Path(__file__).resolve().parents[1] / "results"
DIRECTIONAL = RESULTS / "directional_calibration"
GAIN_PENALTY = 500.0
DIRECTION_READINGS = 20


@cache
def example(day=1):
    if day not in (1, 2):
        raise ValueError("Choose replay day 1 or 2.")
    signed = CalibrationModel.load(RESULTS / "sparse_calibration/calibrator.npz")
    directional = CalibrationModel.load(DIRECTIONAL / "calibrator.npz")
    with np.load(DIRECTIONAL / f"subject20_s{day}_t5_replay.npz", allow_pickle=False) as data:
        return signed, directional, dict(data)


def window_pairs(data, samples, volts, seconds):
    keep = samples < seconds * EMG_HZ
    x, y = match_windows(data["support_ends"], data["support_x"], samples[keep], volts[keep])
    return x, y, int(keep.sum())


def fit_wearer(model, x, y):
    """Limit each directional head's update to the movements present in trial 1."""
    session = model.start()
    session.add_pairs(x, y)
    base = model.base
    if not base.directional or not session.used:
        return session.fit()

    # The population intercepts are the mean flexion and extension magnitudes in training.
    flexion, extension = np.split(base.bias, 2)
    force_scale = flexion + extension
    heads = base.predict_heads(x)
    flex_pred, ext_pred = np.split(heads, 2, axis=1)
    predicted = (ext_pred - flex_pred) / force_scale
    observed = y / force_scale
    cross = (predicted * observed).sum(axis=0)
    energy = (predicted**2).sum(axis=0)
    hand_gain = np.clip((cross.sum() + GAIN_PENALTY) / (energy.sum() + GAIN_PENALTY), 0, 1)
    finger_gain = np.clip((cross + GAIN_PENALTY * hand_gain) / (energy + GAIN_PENALTY), 0, 2)

    target = base.targets(y)
    head_gain = np.tile(finger_gain, 2)
    offset = (target - head_gain * heads).sum(axis=0) / (len(y) + GAIN_PENALTY)
    # A short prefix estimates gains and offsets. Phase in the full fit from one to two pairs per coefficient.
    full_fit = np.clip(len(x) / (len(base.mean) + 1) - 1, 0, 1)
    fitted = session.fit() if full_fit else base
    # A reading at the typical magnitude counts once for its direction. Near-rest readings count less.
    coverage = (np.minimum(target / base.bias, 1)**2).sum(axis=0)
    personal = full_fit * np.minimum(coverage / DIRECTION_READINGS, 1)
    population = (1 - personal) * head_gain
    return replace(base, weights=population * base.weights + personal * fitted.weights,
                   bias=population * base.bias + personal * fitted.bias + (1 - full_fit) * offset)


def fit_profiles(readings, seconds, day=1):
    signed, directional, data = example(day)
    samples, volts = parse_measurements(StringIO(readings))
    if seconds not in (5, 25):
        raise ValueError("Choose a 5 or 25 second calibration window.")
    if samples[-1] >= data["support_ends"][-1]:
        raise ValueError(f"Trial 1 timestamps must be between 0 and {data['support_ends'][-1] - 1} EMG samples.")
    x, y, count = window_pairs(data, samples, volts, seconds)
    profiles = [directional.base, fit_wearer(signed, x, y), fit_wearer(directional, x, y)]
    return profiles, samples, volts, count, len(y)


def prediction_curves(profiles, data, flexor=1.0, extensor=1.0):
    features = data["query_x"]
    if (flexor, extensor) != (1.0, 1.0):
        if not all(0 <= g <= 2 for g in (flexor, extensor)):
            raise ValueError("EMG gain must be between 0 and 2.")
        # A constant nonnegative gain commutes with the causal filters, RMS and window means.
        gain = [flexor if name.startswith("F") else extensor for name in profiles[0].electrodes]
        features = features * np.tile(gain, 3)
    return [percent_mvc(profile.predict(features), data["mvc_scales"]) for profile in profiles]


def replay(readings, seconds, day=1):
    _, directional, data = example(day)
    profiles, samples, volts, count, paired = fit_profiles(readings, seconds, day)
    measured = data["measured_pct_mvc"]
    predictions = prediction_curves(profiles, data)
    errors = np.array(predictions) - measured
    # Keep one error per finger and method. The trial summary weights all five fingers equally.
    metrics = {"rmse": np.sqrt(np.mean(errors**2, axis=1)).T.tolist(),
               "mae": np.mean(np.abs(errors), axis=1).T.tolist()}
    correlation = [float(np.corrcoef(actual, fitted)[0, 1]) if np.ptp(actual) and np.ptp(fitted) else None
                   for actual, fitted in zip(measured.T, predictions[-1].T, strict=True)]
    other = 25 if seconds == 5 else 5
    x, y, _ = window_pairs(data, samples, volts, other)
    window_rmse = {seconds: float(np.mean([row[2] for row in metrics["rmse"]])), other: None}
    if len(y):
        curve, = prediction_curves([fit_wearer(directional, x, y)], data)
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
                time=data["time_s"].tolist(), forces=[c.T.round(4).tolist() for c in [measured, *predictions]],
                correlation=correlation)


def adjusted_predictions(readings, seconds, flexor, extensor, day=1):
    profiles, *_ = fit_profiles(readings, seconds, day)
    curves = prediction_curves(profiles, example(day)[2], flexor, extensor)
    return {"predictions": [c.T.round(4).tolist() for c in curves]}
