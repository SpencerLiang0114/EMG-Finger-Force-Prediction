# Predicting fingertip force from forearm EMG

These models use surface electromyography (EMG) from the forearm to estimate how hard each finger pushes or pulls. In the HySER Random task, 20 people pushed and pulled against force sensors with any combination of fingers. Each person completed five 25-second trials on each of two days.

[Open the interactive demo](https://spencerliang0114.github.io/EMG-Finger-Force-Prediction/) · [Explore the signal pipeline](docs/pipeline.md) · [Run locally](#run-locally)

## Within-person benchmark

With **four fully labeled trials from the same day**, a 50/50 blend of a Transformer and directional ridge averaged **6.3577% MVC** error on the fifth trial. Each trial served as the test trial once. We calculated root mean square error (RMSE) as a percentage of maximum voluntary contraction (MVC) for each finger, then averaged the 1,000 scores across five fingers and 200 held-out trials.

| Model | Mean RMSE (% MVC) |
| --- | ---: |
| Pretrained and fine-tuned Transformer + directional ridge | **6.3577** |
| Personal-only Transformer + directional ridge | 6.6184 |
| Directional ridge alone | 6.8569 |
| Pretrained and fine-tuned Transformer alone | 6.9528 |
| Reproduced paper FIR baseline | 8.5745 |

Both branches use the same 410 ms of offline-filtered EMG from 256 electrodes. Directional ridge estimates extension and flexion separately and subtracts flexion from extension. The Transformer learns from the other 19 wearers before fine-tuning on the four personal trials. Pretraining lowered the blend’s mean error for **all 20 wearers**. Equal weighting also gave lower mean error than learning one weight for the hand (6.3702) or one per finger (6.3836).

[Inspect one prediction](https://spencerliang0114.github.io/EMG-Finger-Force-Prediction/#pipeline/model) · [Compare wearers](https://spencerliang0114.github.io/EMG-Finger-Force-Prediction/#evidence) · [Training schedules](docs/training_strategies.md) · [Blend weights](docs/within_subject_mixers.md#fixed-and-learned-blend-weights)

![Measured index-finger force, directional ridge, Transformer and their equal blend for participant 2, day 1, trial 4.](results/within_subject_blend_replay.png)

The [benchmark replay](https://spencerliang0114.github.io/EMG-Finger-Force-Prediction/#results) opens on a particularly accurate example. Participant 2 had the lowest average blend error. Among their traces where the blend beat both branches, this index-finger trace had the lowest RMSE (2.2666% MVC).

## Short calibration

Both calibration studies use **one short recording** from the test day. Trial 1 pairs EMG with five-finger force readings at 5 Hz. The first three readings arrive before a full 410 ms of EMG is available, leaving 22 usable pairs in 5 seconds or 122 in 25 seconds. We freeze the fit and report mean RMSE in % MVC on trials 2–5 across 20 wearers.

| Decoder | Starting model | Test day | Before calibration | 5 seconds | 25 seconds |
| --- | --- | --- | ---: | ---: | ---: |
| 256-electrode blend | Population | Day 1 | 11.66 | 11.71 | **10.14** |
| 256-electrode blend | Population | Day 2 | 13.42 | 13.15 | **10.44** |
| 256-electrode blend | Personalized on day 1 | Day 2 | 23.18 | 13.03 | **9.94** |
| 16-electrode ridge | Population | Day 1 | 12.48 | 12.27 | **10.93** |
| 16-electrode ridge | Population | Day 2 | 14.54 | 14.27 | **11.23** |

### 256-electrode hybrid calibration

In each fold, we trained the population model on 12 wearers and used four other wearers to select the calibration rule. We evaluated that rule on the remaining four wearers. For the returning-wearer study, we first personalized the model on each wearer’s five day-one trials.

Carrying the personal model into day two gave higher error than starting from the population model (23.18 vs. 13.42). **Fresh 25-second calibration lowered error for all 20 returning wearers.** After both models received the same readings, the personal model averaged 0.50 MVC points less error (paired 95% interval −0.35 to 1.29).

[Compare calibration windows](https://spencerliang0114.github.io/EMG-Finger-Force-Prediction/#results/dense-calibration) · [See each wearer’s change](https://spencerliang0114.github.io/EMG-Finger-Force-Prediction/#evidence/dense-calibration) · [Methods and uncertainty](docs/dense_calibration.md)

### 16-electrode calibrated replay

The [streaming decoder](scripts/wearable_decoder.py) filters raw EMG as it arrives and predicts five signed forces at 51.2 Hz. The 5-second fit adjusts gains and offsets. The 25-second fit also updates electrode weights for movements observed during calibration. Across both days, the longer fit lowered five-finger RMSE on **143 of 160 trials** compared with the population model. This exploratory evaluation includes participants used during development.

In the [calibrated replay](https://spencerliang0114.github.io/EMG-Finger-Force-Prediction/#results/replay), use **Edit readings** to change trial 1 fingertip voltages, then **Refit models** to see how the predictions change on trial 5. Participant 20’s trial 5 showed the largest average improvement across days among 12 matched trial pairs. [Compare all 20 wearers](https://spencerliang0114.github.io/EMG-Finger-Force-Prediction/#evidence/replay) · [Replay scores](results/directional_calibration/replay_scores.csv) · [Fit a personal model](docs/directional_calibration.md#fit-a-personal-model)

![Participant 20’s held-out index-finger force on both days, before and after 25 seconds of calibration.](results/directional_calibration/replay.png)

## Run locally

From the repository root, run the demo with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv run --python 3.12 scripts/replay_calibration.py
```

Open [http://127.0.0.1:8050](http://127.0.0.1:8050/). The repository includes the replay signals, model data and charts. After uv installs Python and the pinned dependencies, the demo runs offline on CPU without downloading HySER.

## Further experiments

- [Finger combinations and calibration tasks](docs/finger_protocols.md) · [Per-finger hybrid updates](docs/hybrid_calibration.md)
- [Electrode array attention](docs/array_attention.md) · [Temporal models](docs/temporal_mixers.md) · [Spatiotemporal models](docs/spatiotemporal_force.md)

## Dataset

Jiang, X., Dai, C., Liu, X., and Fan, J. (2023). *Open Access Dataset and Toolbox of High-Density Surface Electromyogram Recordings*, version 2.0.0. PhysioNet. The bundled replay and measurements derive from the Random and MVC tasks under the Open Data Commons Attribution License v1.0. [Dataset DOI](https://doi.org/10.13026/hxan-pe94) · [PhysioNet release and license](https://physionet.org/content/hd-semg/2.0.0/) · [Original paper](https://doi.org/10.1109/TNSRE.2021.3082551) · [PhysioNet citation](https://doi.org/10.1038/s44360-026-00096-z)

## Tests and reproduction

Run the suite from the repository root on macOS or Linux.

```sh
PYTHONPATH=scripts uv run --python 3.12 --with-requirements tests/requirements.txt python -m unittest discover -s tests
```

To include the five raw-record integration tests, first run `bash scripts/download_hyser.sh --example` (about 80 MB). To include the optional Mamba-2 test, add `--with transformers==4.56.2` before `python -m unittest`. Full retraining uses larger downloads.

- [Within-person benchmark](docs/within_subject_mixers.md#reproduce) · [Paper FIR baseline](docs/reproduction.md#reproduce-the-paper)
- [256-electrode hybrid calibration](docs/dense_calibration.md#reproduce) · [16-electrode calibration and replay](docs/directional_calibration.md#reproduce-the-experiments)

To preview the GitHub Pages version with in-browser refitting and the downloadable scores, export the site and serve it locally. [Open the static benchmark demo](http://127.0.0.1:8000/#results)

```sh
uv run --python 3.12 scripts/replay_calibration.py --export-pages /tmp/emg-force-site
python3 -m http.server 8000 --bind 127.0.0.1 --directory /tmp/emg-force-site
```
