# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0"]
# ///
"""Export one matched 410 ms history from the benchmark replay's HySER recording."""

import json
from pathlib import Path

import numpy as np

from force_signal import EMG_HZ, FINGERS, FORCE_HZ, HISTORY, WINDOW, force_on_emg_grid
from recording_io import read_volts
from reproduce_random import mvc_scales, percent_mvc


def main():
    root = Path(__file__).resolve().parents[1]
    dataset = root / "data/hyser/2.0.0"
    with np.load(root / "results/within_subject_replay.npz") as replay:
        subject, session, trial = (int(replay[k]) for k in ("subject", "session", "trial"))
        finger = str(replay["finger"])
    visit = f"subject{subject:02d}_session{session}"
    directory = dataset / "random_dataset" / visit
    channel = "FD-3-3"
    start_s = 15
    start = start_s * EMG_HZ
    stop = start + HISTORY * WINDOW
    emg = {}
    for kind in ("raw", "preprocess"):
        volts = read_volts(directory / f"random_{kind}_sample{trial}", EMG_HZ, 1,
                           names=[channel], start=start, stop=stop)
        emg[kind] = (1000 * volts[:, 0]).round(6).tolist()

    volts = read_volts(directory / f"random_force_sample{trial}", FORCE_HZ, len(FINGERS))
    normalized = percent_mvc(volts, mvc_scales(dataset / "mvc_dataset" / visit))
    aligned = force_on_emg_grid(normalized)
    col = FINGERS.index(finger)
    # Retain all 100 Hz readings in the same half-open interval as the EMG.
    force_stop = (stop * FORCE_HZ + EMG_HZ - 1) // EMG_HZ
    force = dict(raw=normalized[start_s * FORCE_HZ:force_stop, col].round(6).tolist(),
                 preprocess=aligned[start:stop, col].round(6).tolist())
    excerpt = dict(subject=subject, session=session, trial=trial, channel=channel, finger=finger,
                   start_s=start_s, emg_hz=EMG_HZ, force_hz=FORCE_HZ, emg=emg, force=force)
    (root / "results/preprocessing_example.json").write_text(json.dumps(excerpt) + "\n")


if __name__ == "__main__":
    main()
