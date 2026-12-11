"""Acquisition adapters for named WFDB signals and timestamped fingertip measurements."""

import csv

import numpy as np

from force_signal import FINGERS, validate_measurements
from result_io import save_csv


FORCE_COLUMNS = tuple(f"{finger}_v" for finger in FINGERS)


def read_volts(path, hz, channels, *, names=None, start=0, stop=None):
    import wfdb

    record = wfdb.read_record(path, layout="uniform", channel_names=names, start=start, stop=stop)
    values = record.signals.values
    if record.metadata.fs != hz or values.shape[1] != channels:
        raise ValueError(f"Unexpected sampling rate or channel count in {path}")
    signals = record.metadata.signals
    expected = names if names is not None else (FINGERS if channels == 5 else None)
    if expected is not None and tuple(s.name for s in signals) != tuple(expected):
        raise ValueError(f"Unexpected channel order in {path}")
    if any(s.units != "V" for s in signals):
        raise ValueError(f"Expected physical volts in {path}")
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite signal in {path}")
    return values


def read_measurements(path):
    with path.open(newline="") as stream:
        return parse_measurements(stream)


def parse_measurements(stream):
    samples, volts = [], []
    reader = csv.DictReader(stream)
    expected = ("emg_sample", *FORCE_COLUMNS)
    if sorted(reader.fieldnames or ()) != sorted(expected):
        raise ValueError(f"Expected CSV columns {', '.join(expected)}")
    for row in reader:
        try:
            if None in row:
                raise ValueError("extra field")
            samples.append(int(row["emg_sample"]))
            volts.append([float(row[k]) for k in FORCE_COLUMNS])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid force measurement on line {reader.line_num}") from exc
    if not samples:
        raise ValueError("No force measurements in CSV")
    return validate_measurements(samples, volts)


def write_measurements(path, samples, volts):
    rows = [dict(emg_sample=at, **dict(zip(FORCE_COLUMNS, y, strict=True)))
            for at, y in zip(samples, volts, strict=True)]
    save_csv(path, rows)
