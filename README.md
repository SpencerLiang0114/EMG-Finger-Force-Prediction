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

1. **Replay recorded data.** In **Results → Calibrated replay**, choose day 1 or 2 and select a finger. The five-finger panel shows measured, before-fit and after-fit force at the cursor. The error card reports RMSE or MAE for the selected finger over all 1,060 scored timestamps. Negative force indicates flexion and positive force indicates extension.
2. **Change the EMG.** Under **Forearm EMG input**, move the flexor or extensor gain and watch the predictions update. Select **Restore recorded EMG** to compare them with the original force measurements again.
3. **Fit a personal model.** Under **Trial 1 → Wearer calibration**, open **Edit measurements**, select a reading, and enter the five measured fingertip voltages. Each timestamp identifies the corresponding recorded EMG window. You can also paste timestamped rows under **Edit measurement CSV**. Select **Refit models** to update the trial 5 replay and its error comparisons below. **Restore example** recovers the original measurements.
4. **Check other wearers.** **Evidence** opens on the day-two comparison between trial-rotation α and the original 0.25 grid. Switch days or calibration budgets to see where each method helped. Each bar averages five fingers and four held-out trials for one wearer. The selector also includes the directional replay and population models.

![Participant 20’s day-one little-finger replay with measured, uncalibrated and calibrated forces. The 25-second fit lowers little-finger RMSE from 26.84 to 13.04% MVC.](results/directional_calibration/replay.png)

## Model and calibration

The replay decoder uses 16 of HySER’s 256 electrodes. A causal filter removes drift and mains interference. Every 40 samples, the decoder summarizes the previous 410 ms of activity into 48 RMS features. Two ridge-regression outputs per finger estimate flexion and extension. Their difference gives signed force at 51.2 Hz. The chart expresses force as a percentage of that finger’s maximum voluntary contraction (% MVC). [Streaming decoder](scripts/wearable_decoder.py) · [Model training](scripts/evaluate_directional_calibration.py)

The population model trained on participants 1–14, with settings checked on participants 15–17. The 5-second example pairs 22 force readings with EMG from trial 1. It estimates a gain for each finger, using the whole hand to stabilize that estimate, and a small offset per direction. The 25-second example supplies 122 pairs. The fit can then adjust the electrode weights separately for flexion and extension. A direction that appears rarely in trial 1 keeps more of the pretrained response. Trial 5 supplies the independent force measurements for scoring. [Calibration implementation](scripts/replay_model.py) · [Method and reproduction](docs/directional_calibration.md#web-replay)

On participant 20’s day-one trial 5, the original 25-second fit nearly erased little-finger extension. Its predicted peak was 6.3% MVC. The revised fit reached 33.4% MVC and the sensor reached 49.1% MVC. Little-finger RMSE over the whole trial was **26.84% MVC before calibration, 15.26 with the original fit and 13.04 with the revised fit**. [Replay and per-finger results](docs/directional_calibration.md#web-replay)

| Held-out recording(s) | Before calibration | Original 25-second fit | Revised 25-second fit |
| --- | ---: | ---: | ---: |
| Demo · participant 20, day 1, trial 5 | 16.27 | 9.58 | 9.27 |
| Demo · participant 20, day 2, trial 5 | 19.39 | 14.74 | 14.78 |
| Day 1 · 20 participants, trials 2–5 | 12.48 | 10.89 | 10.93 |
| Day 2 · 20 participants, trials 2–5 | 14.54 | 11.23 | 11.23 |

Values are mean per-finger RMSE in % MVC. The day-one demo was selected for its improvement under the original fit. On both replay days, the revised 25-second fit lowers both RMSE and MAE for every finger. At five seconds, day-two little-finger MAE rises from 10.51 to 10.58% MVC. Across the 160 trials in the grouped evaluation, the 25-second replay fit lowers mean RMSE on 143 and mean MAE on 141 compared with the population model. [Paired replay and cohort scores](results/directional_calibration/replay_scores.csv)

For free movement, use one 25-second calibration with varied finger combinations and measure all five fingertip forces together. A separate comparison found that five independent neural networks gave similar errors to one shared network, and the original directional fit outperformed both. Single-finger calibration worked best when scoring only the cued finger on a new isolated contraction. [Model and calibration experiments](docs/finger_protocols.md)

For the 16-electrode ridge–Transformer hybrid, each finger’s α controls how much of its personal calibration to retain. Learning continuous weights while rotating day-one validation trials gave the lowest day-two error among the α methods tested. Compared with the original 0.25 grid, RMSE fell from **13.42 to 13.16% MVC at 5 s** (16/20 wearers improved) and **11.09 to 10.94 at 25 s** (18/20). On day one the original grid had lower mean error at both budgets. The demo’s **Evidence** view shows the paired change for each wearer. [Calibration study](docs/hybrid_calibration.md) · [Fitted weights](results/calibration_hybrid/update_weights.csv)

## Trade-offs

- The replay’s flexor and extensor controls scale the recorded EMG input. Calibration learns separate gains on the model outputs. The Python decoder also accepts packets of raw EMG. [Original directional fit and raw-record CLI example](docs/directional_calibration.md#fit-a-personal-model)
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

To preview the GitHub Pages version with in-browser refitting and the downloadable scores, export the site and serve it locally. [Open the static calibration demo](http://127.0.0.1:8000/#results/replay)

```sh
uv run --python 3.12 scripts/replay_calibration.py --export-pages /tmp/emg-force-site
python3 -m http.server 8000 --bind 127.0.0.1 --directory /tmp/emg-force-site
```
