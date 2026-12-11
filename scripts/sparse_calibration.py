"""Fit a five-force decoder from timestamped fingertip measurements and causal EMG features."""

from dataclasses import dataclass, replace
from operator import index

import numpy as np
from scipy import linalg

from force_signal import FINGERS, HISTORY, WINDOW, validate_measurements
from result_io import save_npz
from wearable_decoder import EMGStream, ForceDecoder


def match_windows(ends, features, samples, volts):
    """Use the latest completed EMG history less than one stride old. All times use the EMG clock."""
    if not len(ends):
        return features[:0], volts[:0]
    positions = np.searchsorted(ends, samples, side="right") - 1
    valid = (positions >= 0) & (samples - ends[positions] < WINDOW)
    return features[positions[valid]], volts[valid]


def guarded_blocks(ends):
    """The withheld block shares no EMG history with any retained calibration reading."""
    for holdout in np.array_split(np.arange(len(ends)), 3):
        if len(holdout):
            train = np.flatnonzero((ends <= ends[holdout[0]] - HISTORY * WINDOW) |
                                   (ends >= ends[holdout[-1]] + HISTORY * WINDOW))
            if len(train):
                yield train, holdout


@dataclass(frozen=True)
class CalibrationModel:
    base: ForceDecoder
    precision: np.ndarray  # One positive-definite coefficient penalty per head, including intercept.
    strength: float
    min_prior_pairs: int = 0  # Lower bound on the count used to scale the ridge penalty.

    def __post_init__(self):
        width = len(self.base.mean) + 1
        if not isinstance(self.min_prior_pairs, (int, np.integer)) or self.min_prior_pairs < 0:
            raise ValueError("Expected a nonnegative integer minimum count for the calibration prior")
        if (self.precision.shape != (len(self.base.bias), width, width) or
                not np.isfinite(self.precision).all() or not np.isfinite(self.strength) or
                self.strength <= 0 or not np.allclose(self.precision, self.precision.transpose(0, 2, 1))):
            raise ValueError("Invalid calibration precision or strength")
        try:
            np.linalg.cholesky(self.precision)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Calibration precision must be positive definite") from exc

    def start(self):
        return CalibrationSession(self)

    def save(self, path):
        fields = dict(calibration_format="sparse-ridge-v1", precision=self.precision, strength=self.strength)
        if self.min_prior_pairs:
            fields.update(calibration_format="sparse-ridge-prior-floor-v1", min_prior_pairs=self.min_prior_pairs)
        save_npz(path, **self.base.arrays(), **fields)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            layout = str(data.get("calibration_format", ""))
            if layout == "sparse-ridge-prior-floor-v1":
                min_prior_pairs = data["min_prior_pairs"].item()
            elif layout == "sparse-ridge-v1":
                min_prior_pairs = 0
            else:
                raise ValueError("Expected a sparse calibration model")
            return cls(ForceDecoder.from_arrays(data), data["precision"], float(data["strength"]), min_prior_pairs)


class CalibrationSession:
    """One wearer's accumulated sufficient statistics, with a packet adapter for raw recordings."""

    def __init__(self, model):
        self.model = model
        width = len(model.base.mean) + 1
        self.gram = np.zeros((width, width))
        self.cross = np.zeros((width, len(model.base.bias)))
        self.used = self.skipped = 0
        self.stream = EMGStream(len(model.base.electrodes))
        self._last_end = self._last_feature = None

    def add_pairs(self, features, volts):
        """Add already synchronized observations, for offline training or an issued EMG window."""
        base = self.model.base
        x, y = np.asarray(features, dtype=float), np.asarray(volts, dtype=float)
        if (x.ndim != 2 or x.shape[1] != len(base.mean) or y.shape != (len(x), len(FINGERS)) or
                not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("Expected aligned finite EMG features and five force voltages")
        z = (x - base.mean) / base.scale
        design = np.column_stack((z, np.ones(len(x))))
        self.gram += design.T @ design
        self.cross += design.T @ (base.targets(y) - (z @ base.weights + base.bias))
        self.used += len(y)

    def push(self, raw, first_sample, force_samples=(), force_v=()):
        """Add a packet and any measurements timestamped in [first_sample, first_sample + len(raw))."""
        first_sample = index(first_sample)
        at, y = validate_measurements(force_samples, force_v)
        if len(at) and (at[0] < first_sample or at[-1] >= first_sample + len(raw)):
            raise ValueError("Force timestamp outside its EMG packet")
        contiguous = self.stream.next_sample == first_sample
        ends, features = self.stream.push(raw, first_sample)
        if not len(raw):
            return 0
        if contiguous and self._last_end is not None:
            ends = np.r_[self._last_end, ends]
            features = np.vstack((self._last_feature, features))
        self._last_end = ends[-1] if len(ends) else None
        self._last_feature = features[-1].copy() if len(ends) else None
        x, y = match_windows(ends, features, at, y)
        if len(y):
            self.add_pairs(x, y)
        self.skipped += len(at) - len(y)
        return len(y)

    def fit(self):
        """Export a standalone prediction model. The population model and session remain reusable."""
        if self.used == 0:
            raise ValueError("No force measurements have a complete EMG history")
        base = self.model.base
        penalty = max(self.used, self.model.min_prior_pairs) * self.model.strength
        delta = np.column_stack([
            linalg.solve(self.gram + penalty * p, self.cross[:, f], assume_a="pos")
            for f, p in enumerate(self.model.precision)
        ])
        return replace(base, weights=base.weights + delta[:-1], bias=base.bias + delta[-1])
