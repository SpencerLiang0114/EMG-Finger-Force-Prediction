# EMGForce · Five-finger force prediction from forearm EMG

**A per-finger FIR–Transformer hybrid reduced mean error on all five fingers in the within-person HySER Random benchmark.** Across 200 held-out trials, mean RMSE was 7.0848% of maximum voluntary contraction (MVC) for the hybrid, 7.4065% for the Transformer and 8.5745% for the reproduced FIR. The hybrid assigns each branch a weight based on the finger and the two current force estimates. [Hybrid results and reproduction](docs/finger_hybrid.md) · [Four standalone models](docs/reproduction.md#within-subject-neural-comparison)

A causal CNN scored **7.6736% MVC** on those same trials, ahead of a CNN–LSTM (8.4440%), LSTM (8.7801%) and RNN (9.4868%). It improved on FIR for all 20 participants. [Architecture designs, research papers and new-wearer results](docs/architecture_comparison.md)

**For new wearers, directional calibration reduced day-two error for 19 of 20 participants.** A 16-electrode decoder estimates five signed fingertip forces at 51.2 Hz. The signed baseline and directional decoder received the same 125 readings over 25 seconds of trial 1. Day-two RMSE on held-out trials fell from **11.97 to 11.23% MVC**, a 6.2% relative reduction (paired 95% interval for the reduction, 0.53–0.95 points). Day one fell from 11.28 to 10.89% MVC, with an interval that includes zero. [Wearable architecture](docs/pipeline.md#wearer-calibration-and-inference) · [Controlled comparisons](docs/directional_calibration.md)

With that budget, a Random calibration trial gave the lowest average error on held-out Random trials on both days. On day two the best of four prescribed movements scored 13.97% MVC, compared with 11.23% for Random. [Three follow-up experiments, individual regressions and reproduction commands](docs/followup_experiments.md)

A 25-second recalibration of the **256-electrode FIR–Transformer hybrid** lowered day-two RMSE from 19.41 to 15.63% MVC across six returning wearers. On the separate 16-electrode benchmark, limiting each finger’s five-second personal update lowered mean error from 12.81 to 11.53 on day one and from 13.94 to 13.42 on day two. [Calibration methods, uncertainty and held-out results](docs/hybrid_calibration.md)

## Run the interview demo

```sh
uv run --python 3.12 scripts/replay_calibration.py
```

The demo opens on **Overview** with the HySER dataset, prediction task, hybrid model and benchmark scores. The tabs follow **Overview → Pipeline → Results → Calibration → Replay → Evidence**. The recordings, models, charts and font are bundled for offline use after dependency setup. [Open the demo](http://127.0.0.1:8050/)

1. Start the pipeline with the recording setup, then follow synchronization and preprocessing to the 410 ms EMG history. [Collection](http://127.0.0.1:8050/#pipeline/acquire)
2. Inspect participant 18’s little finger at 15 seconds. The branches predict opposite directions. Change the finger or time to see how the learned gate combines their signed estimates. [Interactive gate](http://127.0.0.1:8050/#pipeline/model)
3. Trace which recordings fit each part of the model, then step through the wearable decoder and calibration. In Results, compare predictions against the fingertip sensor for participant 2, the best-scoring wearer (3.7953% MVC across ten trials). The middle finger on day 1, trial 2 had this wearer’s lowest hybrid RMSE among traces where it beat both branches (2.22% MVC, versus 2.49 for the Transformer and 3.20 for FIR). [Training split](http://127.0.0.1:8050/#pipeline/design) · [Held-out recording](http://127.0.0.1:8050/#results/recording)

The **Calibration** page shows the first-time and returning wearer studies alongside the directional replay result. In **Pipeline → Calibration**, open **Fit trial 1 measurements** to refit the directional decoder on participant 20’s day-one measurements and replay trial 5. This recording had the largest five-finger RMSE reduction among the reference decoder’s 24 held-out trials after 25 seconds of calibration (16.27 to 9.58% MVC). [Calibration results](http://127.0.0.1:8050/#calibration) · [Editable fit](http://127.0.0.1:8050/#pipeline/calibration)

![Recorded forearm EMG, five fingertip readouts, held-out force predictions and before/after trial error](results/directional_calibration/replay.png)

## Force-reading budget

The original signed decoder used **20× fewer force readings over 25 seconds**. Across 20 held-out people and 160 scoring trials, mean RMSE rose by 0.13 MVC points on day one and 0.10 on day two. The upper bounds of both paired 95% intervals were 0.28 points, within the 0.5-point margin set before evaluation. Each reading contains all five fingertip voltages. [Paired results](results/sparse_calibration/paired.csv)

| Calibration input | Readings | Elapsed time | Day 1 RMSE (%MVC) | Day 2 RMSE (%MVC) |
| --- | ---: | ---: | ---: | ---: |
| Continuous force at 100 Hz | 2,500 | 25 s | 11.14 | 11.87 |
| Sparse force at 5 Hz | 125 | 25 s | 11.28 | 11.97 |
| Sparse readings concentrated in the first five seconds | 125 | 5 s | 13.46 | 14.99 |

Spreading the readings across 25 seconds helped 18 of 20 people on day one and all 20 on day two compared with concentrating them in five seconds. Both schedules supplied 122 distinct usable EMG windows. [Matched-reading comparison](results/sparse_calibration/schedule.csv) · [Method, ablations and failure cases](docs/sparse_calibration.md)

## Fit a personal model

From the repository root, use Bash, `curl`, `shasum` and `uv`. The first command downloads about 53 MB of HySER signals. The second fits a decoder from participant 18's first recording and the supplied 125-row measurement file.

```sh
bash scripts/download_hyser.sh --example
uv run --python 3.12 scripts/calibrate_wearer.py \
  --model results/directional_calibration/calibrator.npz \
  --emg data/hyser/2.0.0/random_dataset/subject18_session1/random_raw_sample1 \
  --labels results/sparse_calibration/subject18_s1_t1_5hz.csv \
  --output /tmp/wearer.npz
```

To supply your own measurements, use the same CSV columns and timestamp each reading on the EMG sample clock. The input adapter reads named channels from a WFDB record. The Python interface also accepts raw voltage packets directly. [Input contract and Python API](docs/sparse_calibration.md#calibration-interface)

## Run a held-out prediction

Replay the exported directional profile on participant 18’s second trial in 40-sample packets and print before/after RMSE and MAE for every finger.

```sh
uv run --python 3.12 scripts/predict_wearable.py \
  --model results/directional_calibration/calibrator.npz --profile /tmp/wearer.npz
```

Use `--trace /tmp/forces.csv` to export measured and predicted forces. Running the script without arguments reproduces the continuous-label signed baseline below, with 25 seconds of calibration. Use `--seconds 5` for its shorter fit. [Baseline trace](results/wearable/example.csv) · [Streaming and calibration API](docs/wearable.md#using-the-decoder)

![Measured and predicted force for each finger on participant 18’s held-out trial, alongside the change in error for every held-out participant on both days](results/wearable/calibration.png)

## What calibration changes

For the continuous-label baseline, each wearer supplies forces from trial 1. Trials 2–5 are held back for scoring. Five participant-grouped folds cover all 20 people on both days, giving 160 distinct evaluation trials. RMSE is expressed as a percentage of the finger’s maximum voluntary contraction (MVC). [Splits and selected penalties](results/wearable/selections.csv) · [Trial and finger scores](results/wearable/scores.csv)

| 16-channel model | Day 1 RMSE (%MVC) | Day 2 RMSE (%MVC) |
| --- | ---: | ---: |
| Population model, no personal labels | 12.69 | 14.49 |
| Five seconds from the current day | 12.92 | 14.15 |
| 25 seconds from the current day | **11.14** | **11.87** |
| Reuse day one’s 25-second profile | — | 14.75 |

Fresh 25-second calibration beat the population model for 19 of 20 people on day one and all 20 on day two. Five seconds helped only 9 of 20 on day one. The figure includes the participant whose day-one error rose sharply and the middle finger that got worse in the example trial. [Participant analysis](docs/wearable.md#where-calibration-fails)

## Reproduce the experiments

Download the raw Random recordings and MVC references for both days. The sparse-calibration runner fits its population model and priors, selects settings on separate validation participants, exports the reference calibrator and scores all 20 outer-fold participants.

```sh
bash scripts/download_hyser.sh --wearable
uv run --python 3.12 scripts/evaluate_directional_calibration.py
uv run --python 3.12 scripts/evaluate_sparse_calibration.py
uv run --python 3.12 scripts/report_sparse_calibration.py
```

The electrode-layout comparison uses the same download and the original continuous force recordings. With 25 seconds of calibration, 256 electrodes scored 10.72% MVC on day one and 10.90% on day two. The 16-electrode layout uses one-sixteenth of the raw sample bandwidth. [Electrode comparison](docs/wearable.md)

```sh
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
uv run --python 3.12 scripts/export_benchmark_replay.py
```

The research pipeline also compares new-user FIR, ridge, Mamba and Transformer models, context lengths, and affine, neural-head and local calibration. Each experiment includes its selection rule, scores and reproduction command. [Pipeline design](docs/pipeline.md) · [Four-model comparison](docs/cross_user_models.md) · [Context lengths](docs/context_calibration.md) · [Five-second calibration studies](docs/five_second_calibration.md)

## Tests

Run after the example download to include the raw-record integration tests. The suite covers packet timing, gaps, sparse-label alignment, independent calibration solves, fold membership, legacy score parity and reconstruction of the paired comparisons.

```sh
PYTHONPATH=scripts uv run --python 3.12 --with numpy==2.3.5 --with scipy==1.15.3 \
  --with wfdb==6.2.0 --with torch==2.8.0 --with mambapy==1.2.0 \
  --with flask==3.1.2 --with plotly==6.3.1 python -m unittest discover -s tests
```

## Dataset

Xinyu Jiang, Chenyun Dai, Xiangyu Liu and Jiahao Fan released HySER v2.0.0 on PhysioNet under the Open Data Commons Attribution License v1.0. The downloader verifies every selected file against the release’s SHA-256 manifest. [Dataset and license](https://physionet.org/content/hd-semg/2.0.0/) · [Original paper](https://doi.org/10.1109/TNSRE.2021.3082551) · [PhysioNet citation](https://doi.org/10.1038/s44360-026-00096-z)
