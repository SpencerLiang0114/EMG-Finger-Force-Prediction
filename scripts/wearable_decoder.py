"""Causal raw-EMG features and a personalized five-force decoder. All signals are in volts."""

from dataclasses import dataclass, replace
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import linalg, signal

from cross_user_fir import calibration_target
from reproduce_random import EMG_HZ, FINGERS, FORCE_HZ, HISTORY, WINDOW, read_volts


GRIDS = ("ED", "EP", "FD", "FP")
ELECTRODES = tuple(f"{grid}-{r}-{c}" for grid in GRIDS for r in (3, 6) for c in (3, 6))
DENSE_ELECTRODES = tuple(f"{grid}-{r}-{c}" for grid in GRIDS for r in range(8, 0, -1)
                         for c in range(8, 0, -1))
FORMAT = "hyser-raw-rms-3-6-12-v1"

# HySER was recorded on 50 Hz mains. Retain the causal filter state for every electrode.
SOS = np.vstack([signal.butter(4, (20, 450), btype="bandpass", fs=EMG_HZ, output="sos"),
                 *(signal.tf2sos(*signal.iirnotch(hz, 35, fs=EMG_HZ)) for hz in range(50, 401, 50))])
INITIAL_STATE = signal.sosfilt_zi(SOS)


def read_emg(directory, trial, electrodes=ELECTRODES, *, stop=None):
    return read_volts(directory / f"random_raw_sample{trial}", EMG_HZ, len(electrodes),
                      names=electrodes, stop=stop)


class EMGStream:
    """Consume contiguous packets in electrode order and return exclusive sample ends and features."""

    def __init__(self, channels=len(ELECTRODES)):
        self.channels = channels
        self.next_sample = None
        self._clear_history()

    def _clear_history(self):
        self.state = None
        self.partial = np.empty((0, self.channels))
        self.history = np.empty((0, self.channels))

    def push(self, samples, first_sample):
        first_sample = index(first_sample)
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 2 or samples.shape[1] != self.channels or not np.isfinite(samples).all():
            raise ValueError(f"Expected finite raw EMG in volts with {self.channels} columns")
        if first_sample < 0 or (self.next_sample is not None and first_sample < self.next_sample):
            raise ValueError("Packet overlaps previous samples or has a negative sample index")
        if not len(samples):
            return np.empty(0, dtype=np.int64), np.empty((0, 3 * self.channels))
        if self.next_sample != first_sample:
            self._clear_history()
        if self.state is None:
            self.state = INITIAL_STATE[:, :, None] * samples[0]
        filtered, self.state = signal.sosfilt(SOS, samples, axis=0, zi=self.state)
        self.next_sample = first_sample + len(samples)
        start = first_sample - len(self.partial)
        filtered = np.concatenate((self.partial, filtered))
        complete = len(filtered) // WINDOW * WINDOW
        self.partial = filtered[complete:].copy()
        blocks = filtered[:complete].reshape(-1, WINDOW, self.channels)
        rms = np.sqrt(np.mean(blocks**2, axis=1))
        envelopes = np.concatenate((self.history, rms))
        self.history = envelopes[-(HISTORY - 1):].copy()
        if len(envelopes) < HISTORY:
            return np.empty(0, dtype=np.int64), np.empty((0, 3 * self.channels))
        histories = sliding_window_view(envelopes, HISTORY, axis=0)
        features = np.concatenate([histories[:, :, span].mean(axis=2)
                                   for span in (slice(-3, None), slice(-9, -3), slice(0, -9))], axis=1)
        last_end = start + complete
        ends = last_end - np.arange(len(features) - 1, -1, -1) * WINDOW
        return ends, features


def prefix_pairs(features, raw_force, seconds):
    """Pair only complete histories with force labels filtered inside the available prefix."""
    n = seconds * EMG_HZ // WINDOW - HISTORY + 1
    if n <= 0 or len(features) < n or len(raw_force) < seconds * FORCE_HZ:
        raise ValueError(f"Incomplete {seconds}-second calibration recording")
    labels = calibration_target(raw_force, seconds)
    return features[:n], labels


@dataclass(frozen=True)
class ForceDecoder:
    electrodes: tuple
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    penalty: float

    def predict(self, features):
        return ((features - self.mean) / self.scale) @ self.weights + self.bias

    def calibrated(self, features, measured):
        """Fit an anchored ridge update on aligned calibration pairs. Preserve the population model."""
        x = (features - self.mean) / self.scale
        if not len(x) or measured.shape != (len(x), len(FINGERS)):
            raise ValueError("Expected one five-force measurement for each calibration history")
        design = np.column_stack((x, np.ones(len(x))))
        residual = measured - (x @ self.weights + self.bias)
        gram = design.T @ design
        gram.flat[::len(gram) + 1] += self.penalty
        delta = linalg.solve(gram, design.T @ residual, assume_a="pos")
        return replace(self, weights=self.weights + delta[:-1], bias=self.bias + delta[-1])

    def save(self, path):
        path = Path(path)
        with TemporaryDirectory(dir=path.parent) as staging:
            pending = Path(staging) / "decoder.npz"
            np.savez(pending, format=FORMAT, electrodes=self.electrodes, fingers=FINGERS,
                     mean=self.mean, scale=self.scale, weights=self.weights, bias=self.bias,
                     penalty=self.penalty)
            pending.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"]) != FORMAT or tuple(data["fingers"]) != FINGERS:
                raise ValueError("Incompatible decoder format or finger order")
            names = tuple(data["electrodes"].tolist())
            model = cls(names, data["mean"], data["scale"], data["weights"], data["bias"],
                        float(data["penalty"]))
        width = 3 * len(names)
        if (not names or len(set(names)) != len(names) or model.mean.shape != (width,) or
                model.scale.shape != (width,) or model.weights.shape != (width, len(FINGERS)) or
                model.bias.shape != (len(FINGERS),) or np.any(model.scale <= 0) or model.penalty <= 0 or
                not all(np.isfinite(a).all() for a in (model.mean, model.scale, model.weights,
                                                       model.bias, model.penalty))):
            raise ValueError("Invalid decoder dimensions, scaling or coefficients")
        return model
