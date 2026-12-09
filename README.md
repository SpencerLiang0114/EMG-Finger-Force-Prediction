# EMGForce · Five-finger force prediction from forearm EMG

EMGForce estimates signed thumb, index, middle, ring and little-finger forces from raw forearm EMG. A 5.2 KiB model takes packets from 16 electrodes and emits five force estimates at 51.2 Hz. A short recording of synchronized EMG and fingertip forces personalizes the model for a new wearer.

Across 20 held-out participants, 25 seconds of calibration gave the 16-channel decoder **11.14% MVC RMSE on day one** and **11.87% on day two**. The matched 256-channel decoder scored **10.72%** and **10.90%**. The sparse layout uses **one-sixteenth of the raw sample bandwidth**. Both layouts use channels from the same HySER recordings. [Paired comparisons](results/wearable/paired_effects.csv) · [Experiment and failure analysis](docs/wearable.md)

## Run a held-out prediction

From the repository root, use Bash, `curl`, `shasum` and `uv`. The example downloads about 53 MB of signals and reuses the saved model. It fits a personal profile on participant 18’s first trial, processes trial 2 in 40-sample packets, and prints before/after RMSE and MAE for every finger.

```sh
bash scripts/download_hyser.sh --example
uv run --python 3.12 scripts/predict_wearable.py
```

Use `--seconds 5` to try the shorter calibration, `--trace /tmp/forces.csv` to export measured and predicted forces, or `--save-profile /tmp/wearer.npz` to save the fitted decoder. The default is 25 seconds. [Saved trace](results/wearable/example.csv) · [Streaming and calibration API](docs/wearable.md#using-the-decoder)

![Measured and predicted force for each finger on participant 18’s held-out trial, alongside the change in error for every held-out participant on both days](results/wearable/calibration.png)

## What calibration changes

Each new wearer supplies labels from trial 1. Trials 2–5 are held back for scoring. Five participant-grouped folds cover all 20 people on both days, giving 160 distinct evaluation trials. RMSE is expressed as a percentage of the finger’s maximum voluntary contraction (MVC). [Splits and selected penalties](results/wearable/selections.csv) · [Trial and finger scores](results/wearable/scores.csv)

| 16-channel model | Day 1 RMSE (%MVC) | Day 2 RMSE (%MVC) |
| --- | ---: | ---: |
| Population model, no personal labels | 12.69 | 14.49 |
| Five seconds from the current day | 12.92 | 14.15 |
| 25 seconds from the current day | **11.14** | **11.87** |
| Reuse day one’s 25-second profile | — | 14.75 |

Fresh 25-second calibration beat the population model for 19 of 20 people on day one and all 20 on day two. Five seconds helped only 9 of 20 on day one. The figure includes the participant whose day-one error rose sharply and the middle finger that got worse in the example trial. [Participant analysis](docs/wearable.md#where-calibration-fails)

## Reproduce the experiments

For the raw-signal comparison, download the Random recordings and MVC references for both days. The runner fits both electrode layouts, selects regularization on separate validation participants and also runs the original 14/3/3 participant split. The report produces the paired uncertainty intervals and figure.

```sh
bash scripts/download_hyser.sh --wearable
uv run --python 3.12 scripts/evaluate_wearable.py
uv run --python 3.12 scripts/predict_wearable.py --trace results/wearable/example.csv
uv run --python 3.12 scripts/report_wearable.py
```

### Reproduce the paper

The within-person FIR reproduction reached **8.5745% MVC**, matching Jiang et al.’s **8.57%** and all 100 published participant–finger entries at their printed precision. A causal Transformer scored **7.4065%** on the same 200 held-out trials. This experiment trains on four trials from the person being tested. [Table VII reproduction](docs/reproduction.md) · [Within-person neural and ridge comparisons](docs/reproduction.md#within-subject-neural-comparison)

```sh
bash scripts/download_hyser.sh --paper
uv run --python 3.12 scripts/reproduce_random.py --output results/random_fir_folds.csv
uv run --python 3.12 scripts/within_subject_models.py --output results/within_subject_models.csv
```

The research pipeline also compares new-user FIR, ridge, Mamba and Transformer models, context lengths, and affine, neural-head and local calibration. Each experiment includes its selection rule, scores and reproduction command. [Pipeline design](docs/pipeline.md) · [Four-model comparison](docs/cross_user_models.md) · [Context lengths](docs/context_calibration.md) · [Five-second calibration studies](docs/five_second_calibration.md)

## Tests

Run after the example download to include the raw-record integration test. The suite covers packet timing, gaps, prefix isolation, calibration fits, fold membership and parity between streamed predictions and saved scores.

```sh
PYTHONPATH=scripts uv run --python 3.12 --with numpy==2.3.5 --with scipy==1.15.3 \
  --with wfdb==6.2.0 --with torch==2.8.0 --with mambapy==1.2.0 python -m unittest discover -s tests
```

## Dataset

Xinyu Jiang, Chenyun Dai, Xiangyu Liu and Jiahao Fan released HySER v2.0.0 on PhysioNet under the Open Data Commons Attribution License v1.0. The downloader verifies every selected file against the release’s SHA-256 manifest. [Dataset and license](https://physionet.org/content/hd-semg/2.0.0/) · [Original paper](https://doi.org/10.1109/TNSRE.2021.3082551) · [PhysioNet citation](https://doi.org/10.1038/s44360-026-00096-z)
