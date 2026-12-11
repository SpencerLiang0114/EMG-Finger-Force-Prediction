"""Bundle the rendered replay, model inputs, and browser Python runtime for GitHub Pages."""

import json
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full"


def export_pages(output, app, html):
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(html, encoding="utf-8")
    shutil.copytree(app.static_folder, output / "static", dirs_exist_ok=True)

    routes = ["dense-calibration.json", "plotly.min.js", "recording/emg.f32", "recording/day2/emg.f32", "benchmark.csv"]
    routes += [f"studies/{study}.csv" for study in
               ("blend-scores", "blend-weights", "directional-transfer", "dense-calibration", "dense-settings",
                "dense-paired", "dense-history", "training-strategies",
                "new-wearers", "returning-wearers", "wearable-models", "within-person-mixers", "finger-hybrid", "replay-calibration",
                "update-weights", "fitted-alphas")]
    client = app.test_client()
    for route in routes:
        with client.get("/" + route) as response:
            if response.status_code != 200:
                raise RuntimeError(f"Could not export {route}: HTTP {response.status_code}")
            path = output / route
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.data)

    modules = ("replay_model", "recording_io", "reproduce_random", "sparse_calibration",
               "wearable_decoder", "force_signal", "result_io")
    paths = [f"scripts/{module}.py" for module in modules]
    paths += ["results/sparse_calibration/calibrator.npz", "results/directional_calibration/calibrator.npz"]
    paths += [f"results/directional_calibration/subject20_s{day}_t5_replay.npz" for day in (1, 2)]
    with ZipFile(output / "replay-model.zip", "w") as model:
        for name in paths:
            model.write(ROOT / name, name)

    runtime = output / "pyodide"
    runtime.mkdir(exist_ok=True)

    def download(name):
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "3",
                        "--output", str(runtime / name), f"{PYODIDE}/{name}"], check=True)

    download("pyodide-lock.json")
    packages = json.loads((runtime / "pyodide-lock.json").read_text())["packages"]
    for name in ("pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip"):
        download(name)
    for package in ("numpy", "openblas", "scipy"):
        download(packages[package]["file_name"])
