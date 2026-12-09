# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Fit a personal force decoder from a raw WFDB EMG record and a CSV of measured fingertip forces."""

import argparse
from pathlib import Path

import numpy as np

from force_signal import EMG_HZ, validate_measurements
from recording_io import read_measurements, read_volts
from sparse_calibration import CalibrationModel


def calibrate_record(model, record, samples, volts):
    samples, volts = validate_measurements(samples, volts)
    session = model.start()
    # Only read EMG through the last measurement and keep one second of raw signal in memory.
    end = int(samples[-1]) + 1 if len(samples) else 0
    for first in range(0, end, EMG_HZ):
        stop = min(first + EMG_HZ, end)
        lo, hi = np.searchsorted(samples, (first, stop))
        raw = read_volts(record, EMG_HZ, len(model.base.electrodes), names=model.base.electrodes,
                         start=first, stop=stop)
        session.push(raw, first, samples[lo:hi], volts[lo:hi])
    return session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emg", required=True, type=Path, help="Raw EMG record stem or .hea file")
    parser.add_argument("--labels", required=True, type=Path, help="Timestamped five-finger force CSV in volts")
    parser.add_argument("--output", required=True, type=Path, help="Destination for the personal decoder NPZ")
    parser.add_argument("--model", type=Path, default=Path("results/sparse_calibration/calibrator.npz"))
    args = parser.parse_args()
    if args.output.resolve() in {p.resolve() for p in (args.model, args.labels, args.emg)}:
        parser.error("Choose a profile output path distinct from the input files")
    try:
        model = CalibrationModel.load(args.model)
        session = calibrate_record(model, args.emg, *read_measurements(args.labels))
        profile = session.fit()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    profile.save(args.output)
    print(f"Saved {args.output} using {session.used} force readings. "
          f"{session.skipped} arrived before a complete EMG history.")


if __name__ == "__main__":
    main()
