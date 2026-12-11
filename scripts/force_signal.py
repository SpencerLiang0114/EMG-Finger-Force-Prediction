"""Shared signal clocks and force-label alignment for the five-finger decoders."""

import numpy as np
from scipy import signal


FINGERS = ("thumb", "index", "middle", "ring", "little")
EMG_HZ, FORCE_HZ = 2048, 100
WINDOW, HISTORY = 40, 21


def force_on_emg_grid(force):
    b, a = signal.butter(8, 10, fs=FORCE_HZ)
    smooth = signal.filtfilt(b, a, force, axis=0, padlen=3 * (len(b) - 1))
    return signal.resample_poly(smooth, EMG_HZ, FORCE_HZ, axis=0)


def windowed_force(force):
    aligned = force_on_emg_grid(force)
    end = len(aligned) // WINDOW * WINDOW
    return aligned[:end].reshape(-1, WINDOW, len(FINGERS)).mean(axis=1)


def calibration_target(raw_force, seconds, context=HISTORY):
    # Cut before the two-sided label filter and resampler so later labels cannot enter the fit.
    return windowed_force(raw_force[:seconds * FORCE_HZ])[context - 1:]


def validate_measurements(samples, volts):
    samples = np.asarray(samples)
    volts = np.asarray(volts, dtype=float)
    if samples.ndim != 1 or (samples.size and samples.dtype.kind not in "iu"):
        raise ValueError("Force timestamps must be integer EMG sample indices")
    samples = samples.astype(np.int64, copy=False)
    if np.any(samples < 0) or np.any(samples[1:] <= samples[:-1]):
        raise ValueError("Force timestamps must be nonnegative and strictly increasing")
    if not len(samples) and volts.shape == (0,):
        volts = volts.reshape(0, len(FINGERS))
    if volts.shape != (len(samples), len(FINGERS)) or not np.isfinite(volts).all():
        raise ValueError("Expected five finite force measurements in volts at each timestamp")
    return samples, volts
