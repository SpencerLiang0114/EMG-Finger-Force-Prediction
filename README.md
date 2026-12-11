# EMG finger force prediction and calibration

This web app predicts thumb, index, middle, ring, and little-finger force from forearm EMG. Replay a HySER recording, change the EMG amplitude, or fit the model with measured forces from a separate calibration trial.

[Open the live demo on GitHub Pages](https://spencerliang0114.github.io/EMG-Finger-Force-Prediction/)

## Run locally

Run this command from the repository root with uv installed. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv run --python 3.12 scripts/replay_calibration.py
```

Open the [calibrated replay in Results](http://127.0.0.1:8050/#results/replay). On the first run, uv installs Python 3.12 if needed and the script’s pinned dependencies. The trained models, example measurements, replay signals, and chart assets are included in the repository. The demo runs on CPU and works offline after setup.

## Try the demo

1. **Replay recorded data.** Press **Play** or scrub the timeline. Select a finger to compare its measured force with predictions before and after calibration. The five-finger panel reports all outputs at the selected instant. Negative values indicate flexion and positive values indicate extension.
2. **Change the EMG.** In **Adjust EMG input**, move the flexor or extensor gain and watch the predictions update. Select **Restore recorded EMG** to compare them with the original force measurements again.
3. **Fit a personal model.** Open **Calibration**, select a trial 1 reading, and enter the five measured fingertip voltages. Each timestamp identifies the corresponding recorded EMG window. You can also paste timestamped rows under **Edit measurement CSV**. Select **Refit models**, then **Replay trial 5 in Results** to see the effect on a separate recording. **Restore example** recovers the original measurements.
4. **Compare models.** In **Results**, **Within-person benchmark** ranks the 256-electrode models across 200 held-out trials. Under **Calibrated replay**, the **16-electrode models on new wearers** table reports day-one and day-two error after 25 seconds of calibration, both for individual models and for their equal-weight blends with directional ridge.

![Trial 5 replay showing recorded EMG, the five fingertip readouts, measured and predicted thumb force, and mean error before and after calibration.](results/directional_calibration/replay.png)

## Model and calibration

The replay decoder uses 16 of HySER’s 256 electrodes. A causal filter removes drift and mains interference. Every 40 samples, the decoder summarizes the previous 410 ms of activity into 48 RMS features. Two ridge-regression outputs per finger estimate flexion and extension. Their difference gives signed force at 51.2 Hz. The chart expresses force as a percentage of that finger’s maximum voluntary contraction (% MVC). [Streaming decoder](scripts/wearable_decoder.py) · [Model training](scripts/evaluate_directional_calibration.py)

The bundled population model trained on participants 1–14, with settings selected on participants 15–17. A new wearer supplies five simultaneous force readings at each calibration timestamp. The fit pairs them with the most recent complete EMG window and adjusts the population weights using regularized least squares. At 5 Hz, a 25-second calibration supplies 125 readings and 122 usable pairs after warm-up. Trial 5 force measurements are used only for evaluation. [Calibration implementation](scripts/sparse_calibration.py) · [Web app](scripts/replay_calibration.py)

| Held-out recording(s) | Before calibration | After 25 seconds |
| --- | ---: | ---: |
| Demo · participant 20, day 1, trial 5 | 16.27 | 9.58 |
| Day 1 · 20 participants, trials 2–5 | 12.48 | 10.89 |
| Day 2 · 20 participants, trials 2–5 | 14.54 | 11.23 |

Values are mean per-finger root mean squared error in % MVC. The demo recording had the largest improvement among the reference model’s 24 held-out trials. The two cohort rows use participant-grouped folds and a fresh calibration each day. [Trial scores](results/directional_calibration/scores.csv) · [Paired cohort results](results/directional_calibration/paired.csv)

For free movement, use one 25-second calibration with varied finger combinations and measure all five fingertip forces together. A separate comparison found that five independent neural networks gave similar errors to one shared network, and the replay's directional decoder outperformed both. Single-finger calibration worked best when scoring only the cued finger on a new isolated contraction. [Model and calibration experiments](docs/finger_protocols.md)

## Trade-offs

- The browser uses recorded EMG with adjustable muscle-group gains. This keeps the entire flow testable on a laptop. The Python decoder also accepts packets of raw EMG. [Streaming API and raw-record example](docs/directional_calibration.md#fit-a-personal-model)
- The 16-electrode model can adapt from a few paired readings. A five-second fit gives only 22 usable pairs and can increase held-out error. The **Results** tab reports a separate 256-electrode FIR–Transformer benchmark trained on four same-day trials per wearer. [Calibration study](docs/directional_calibration.md) · [Within-person benchmark](docs/finger_hybrid.md)

Masking one array at a time shows which forearm regions each finger prediction relies on. A matched experiment tests whether learning additional array weights improves 16- and 256-electrode predictions. [Array attention results](docs/array_attention.md)

On the same 16 electrodes, after 25 seconds of fresh day-two calibration, the Transformer–ridge blend scored 10.99% MVC RMSE and Mamba-2–ridge scored 11.26%. The experiment also compares multiscale causal convolution, two compact state-space models, and carrying a profile over from day one. [Temporal model comparison](docs/temporal_mixers.md)

Adding a local electrode-array block to a selective temporal encoder reduced day-one error for 17 of 20 wearers. After fresh day-two calibration, 10 of 20 improved. [FacePhys-inspired architectures and paired ablations](docs/spatiotemporal_force.md)

## Dataset

Jiang, X., Dai, C., Liu, X., and Fan, J. (2023). *Open Access Dataset and Toolbox of High-Density Surface Electromyogram Recordings*, version 2.0.0. PhysioNet. The bundled replay and measurements derive from the Random and MVC tasks under the Open Data Commons Attribution License v1.0. [Dataset DOI](https://doi.org/10.13026/hxan-pe94) · [PhysioNet release and license](https://physionet.org/content/hd-semg/2.0.0/) · [Original paper](https://doi.org/10.1109/TNSRE.2021.3082551) · [PhysioNet citation](https://doi.org/10.1038/s44360-026-00096-z)

## Tests and reproduction

Run the suite from the repository root on macOS or Linux.

```sh
PYTHONPATH=scripts uv run --python 3.12 --with-requirements tests/requirements.txt python -m unittest discover -s tests
```

The suite uses the bundled artifacts. To include the five raw-record integration tests, first run `bash scripts/download_hyser.sh --example` (about 80 MB). Full retraining uses a larger download. [Reproduce the calibration study](docs/directional_calibration.md#reproduce-the-experiments) · [Reproduce the within-person benchmark](docs/reproduction.md#reproduce-the-paper)
