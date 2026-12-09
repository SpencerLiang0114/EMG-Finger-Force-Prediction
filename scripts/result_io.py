"""Write complete artifacts before replacing an earlier run."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def save_npz(path, **arrays):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / "model.npz"
        np.savez(pending, **arrays)
        pending.replace(path)


def save_csv(path, rows):
    with TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / path.name
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(path)
