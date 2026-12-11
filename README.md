# EMG finger force prediction and calibration

The **50/50 blend of a pretrained Transformer and directional ridge** scored **6.3577% MVC RMSE** across 200 held-out within-person trials. Directional ridge alone scored 6.8569, the fine-tuned Transformer 6.9528, direct ridge FIR 8.1819 and the paper FIR reproduction 8.5745. Learning one shared weight scored 6.3702 and learning a weight per finger scored 6.3836. [Model and evaluation](docs/within_subject_mixers.md#fixed-and-learned-blend-weights)

**For a returning wearer, 25 seconds of fresh calibration reduced day-two error from 23.18 to 9.94% MVC** with the rule selected on validation wearers. Updating both readouts fully had the lowest observed day-two mean, 9.60. For first-time calibration, the validation-selected rule scored 10.14 on day one and 10.44 on day two. Each calibration result uses four separate test trials per person. [256-electrode calibration study](docs/dense_calibration.md)

[Open the benchmark replay](https://spencerliang0114.github.io/EMG-Finger-Force-Prediction/#results) · [Inspect the architecture](docs/pipeline.md#model-architectures)

![Held-out index-finger force for participant 2, day 1, trial 4, showing the measured signal, both model branches and their equal blend.](results/within_subject_blend_replay.png)

## Run locally

Run this command from the repository root with uv installed. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv run --python 3.12 scripts/replay_calibration.py
```

Open the [within-person benchmark](http://127.0.0.1:8050/#results), the [256-electrode hybrid calibration](http://127.0.0.1:8050/#results/dense-calibration), or the [16-electrode calibration replay](http://127.0.0.1:8050/#results/replay). On the first run, uv installs Python 3.12 if needed and the script’s pinned dependencies. The trained models, example measurements, replay signals, and chart assets are included in the repository. The demo runs on CPU and works offline after setup.

## Try the demo

1. **Replay the winning model.** In **Results → Within-person benchmark**, switch fingers or scrub the held-out recording to compare measured force, directional ridge, Transformer and their average. **Pipeline → Architectures** shows the two directional heads and both branches’ contributions at any timestamp.
2. **Compare both days.** In **Results → Calibrated replay**, press **Play** or scrub either graph. Both show participant 20’s trial 5 on the same time and force scales. The initial index-finger trace has a calibrated Pearson correlation of 0.866 on day one and 0.955 on day two across all 1,060 scored timestamps. Choose another finger to compare the same movement channel on both days.
3. **Inspect the signals.** Expand a day’s **five-finger output** to see forces at the playhead, or open its **forearm EMG input** to adjust flexor and extensor gain. **Restore recorded EMG** returns that day to the measured input.
4. **Fit a personal model.** Under **Trial 1 → Wearer calibration**, choose a day’s calibration window or select **Edit readings** to change the five fingertip voltages paired with a recorded EMG window. You can also paste rows under **Edit measurement CSV**. **Refit models** updates that day’s trial 5 graph and errors. **Restore example** recovers its original measurements.
5. **Compare short calibrations.** In **Results → Hybrid calibration**, switch between a population model and a returning wearer’s day-one model. Compare the 5- and 25-second fits on participant 20’s held-out trial and in the 20-wearer table.
6. **Check other wearers.** **Evidence** shows the change in error for each wearer. Compare [pretraining](http://127.0.0.1:8050/#evidence), [hybrid calibration](http://127.0.0.1:8050/#evidence/dense-calibration), or [calibrated replay](http://127.0.0.1:8050/#evidence/replay). Expand **Participant scores** for exact values or **Research data** for the CSV files.

![Synchronized day-one and day-two index-finger force traces for participant 20’s held-out trial 5.](results/directional_calibration/replay.png)

## 16-electrode model and calibration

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

For the 16-electrode ridge–Transformer hybrid, each finger’s α controls how much of its personal calibration to retain. Learning continuous weights while rotating day-one validation trials gave the lowest day-two error among the α methods tested. Compared with the original 0.25 grid, RMSE fell from **13.42 to 13.16% MVC at 5 s** (16/20 wearers improved) and **11.09 to 10.94 at 25 s** (18/20). On day one the original grid had lower mean error at both budgets. In **Evidence → Calibrated replay**, choose **Trial-rotation α vs. 0.25 grid** to see each wearer’s change. [Calibration study](docs/hybrid_calibration.md) · [Fitted weights](results/calibration_hybrid/update_weights.csv)

## Trade-offs

- The replay’s flexor and extensor controls scale the recorded EMG input. Calibration learns separate gains on the model outputs. The Python decoder also accepts packets of raw EMG. [Original directional fit and raw-record CLI example](docs/directional_calibration.md#fit-a-personal-model)
- The 16-electrode model can adapt from a few paired readings. A five-second fit gives only 22 usable pairs and can increase held-out error. The 256-electrode calibration experiment uses offline-preprocessed EMG and scores a separate set of trial holdouts from the four-trial training benchmark. [Wearable calibration](docs/directional_calibration.md) · [Dense calibration](docs/dense_calibration.md)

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

The suite uses the bundled artifacts. To include the five raw-record integration tests, first run `bash scripts/download_hyser.sh --example` (about 80 MB). Full retraining uses a larger download. [Reproduce the calibration study](docs/directional_calibration.md#reproduce-the-experiments) · [Reproduce the winning model](docs/within_subject_mixers.md#reproduce) · [Reproduce the paper FIR benchmark](docs/reproduction.md#reproduce-the-paper)

To preview the GitHub Pages version with in-browser refitting and the downloadable scores, export the site and serve it locally. [Open the static benchmark demo](http://127.0.0.1:8000/#results)

```sh
uv run --python 3.12 scripts/replay_calibration.py --export-pages /tmp/emg-force-site
python3 -m http.server 8000 --bind 127.0.0.1 --directory /tmp/emg-force-site
```
