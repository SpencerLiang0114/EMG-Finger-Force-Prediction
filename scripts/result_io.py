"""Write a complete result table before replacing an earlier run."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory


def save_csv(path, rows):
    with TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / path.name
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(path)
