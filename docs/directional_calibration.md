# Calibrating flexion and extension separately

With the same 16 electrodes and the same 125 fingertip readings, the directional decoder lowered day-two RMSE from **11.97 to 11.23% MVC**. Nineteen of 20 wearers improved. The paired reduction was **0.74 percentage points** (95% interval 0.53–0.95), or 6.2% relative to the original sparse calibrator. Each wearer calibrated afresh on each day. [Paired effects](../results/directional_calibration/paired.csv)

## How the fit works

The force transducer reports one signed voltage per finger. A negative reading represents flexion and a positive reading represents extension. From each measured voltage $y$, form two targets, $\max(-y,0)$ and $\max(y,0)$. They describe the two directions of the measured net force. Individual muscle forces are unobserved.

The original decoder fits one linear function of 48 causal EMG features per finger. The new decoder fits two. The flexion head gives coefficients on extensor grids four times the ridge penalty of coefficients on flexor grids. The extension head reverses those penalties. All 16 electrodes contribute to both heads. Each measurement supplies targets for both directions of all five fingers.

Day-one training participants supply the population heads and feature scaling. For a new wearer, keep that scaling fixed and use their sparse readings to fit a ridge correction to each head. The correction has the same electrode penalties and a unit penalty weight on its intercept. At inference, rectify both head outputs at zero and subtract flexion from extension. This gives a piecewise-linear signed prediction. A saved profile takes **7.1 KiB**. Filtering a 40-sample packet, computing features and predicting all five forces took **0.035 ms p95** on an Apple M5 Pro across 1,240 recorded-signal updates, against a 19.53 ms update interval. [Decoder](../scripts/wearable_decoder.py) · [Calibration implementation](../scripts/sparse_calibration.py) · [Timing](../results/directional_calibration/latency.csv)

## Where the gain comes from

Every fitted row below uses the same 25 seconds of EMG and the same 125 five-finger readings at 5 Hz. Three readings precede the first complete EMG history, leaving 122 pairs.

| Method | Day 1 RMSE (%MVC) | Day 2 RMSE (%MVC) |
| --- | ---: | ---: |
| Directional population, before calibration | 12.48 | 14.54 |
| Original sparse calibration | 11.28 | 11.97 |
| Signed ridge, retuned on the new validation grid | 11.23 | 11.92 |
| Same directional population model, one signed correction per finger | 11.23 | 11.89 |
| Two rectified heads, uniform electrode penalties | **10.86** | 11.40 |
| Two rectified heads, direction-specific electrode penalties | 10.89 | **11.23** |

The **same-start comparison** holds the population prediction fixed. Refitting both branches beat adding a single signed correction by 0.34 points on day one (paired 95% interval 0.02–0.64) and 0.66 on day two (0.43–0.88). Direction-specific electrode penalties supplied a smaller gain over uniform penalties on day two, 0.16 points (0.04–0.30). Uniform penalties scored 0.02 points better on day one. The two branch fits account for most of the difference from signed ridge. [All controls and paired intervals](../results/directional_calibration/paired.csv)

Against the original sparse calibrator, day-one error fell for 14 of 20 participants. Its mean change of −0.39 points had a paired 95% interval of −0.75 to +0.01. Participant 05 regressed by 2.12 points. Mean RMSE in transducer units also fell, from 63.73 to 62.27 mV on day one and 65.02 to 61.58 mV on day two. [Trial and finger scores](../results/directional_calibration/scores.csv)

## Five-second calibration

Five seconds at 5 Hz gives 25 readings. Three fall inside the initial EMG warm-up. Each head therefore has **22 observations for 49 coefficients** (48 standardized features and an intercept). The original fit increased mean error on both days compared with using the population weights. That failure motivated a follow-up on the same cohort.

For one head, let $Z$ contain the observed feature rows plus an intercept, $r$ the measured target minus the population head’s linear output, and $P$ the existing electrode penalty matrix. The original fit solved $(Z^T Z + n\lambda P)\Delta w = Z^T r$. The revised fit uses $\max(n,122)\lambda P$. The reference count comes from the 25-second schedule used to select $\lambda$ on day-one validation participants. With 22 observations the total penalty is 5.55 times the original. At 122 or more observations the two solves coincide. The features, population weights, calibration readings and scoring timestamps are shared. [Calibration solver](../scripts/sparse_calibration.py) · [Fold runner](../scripts/evaluate_directional_calibration.py)

| Five-second trial-1 prefix | Population RMSE (%MVC) | Original fit | Revised fit | Reduction vs original, MVC points (paired 95% interval) | Wearers improved vs original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Day 1 | 12.48 | 13.39 | 12.81 | 0.59 (−0.05 to 1.36) | 14/20 |
| Day 2 | 14.54 | 14.65 | 13.94 | 0.71 (0.41 to 1.02) | 18/20 |

Compared directly with skipping calibration, the revised five-second fit raised day-one mean error by 0.33 points and lowered day-two mean error by 0.60 points. Both paired intervals include zero. The clearer five-second result is the improvement over the original update on day two. For the 25-second fit, both rules produced identical scores for every trial and finger. The downloadable calibrator and the demo use the revised rule. [Paired results](../results/directional_calibration/paired.csv) · [Trial and finger scores](../results/directional_calibration/scores.csv)

## Evaluation

The five outer folds each train on 12 participants, select settings on four and score four. Method development used day-one participants 01–10 for fitting and 11–14 for exploratory comparisons, including nonlinear features and alternative direction encodings. Some of these people therefore also contribute to the grouped estimate. The two-head rule and fourfold penalty were fixed before running this comparison. Day two contributed no training data or model-selection scores. All results are from HySER.

For each fold, the new models select the population ridge penalty from 0.01, 0.1, 1 and 10 and the calibration strength from 0.001, 0.01, 0.03, 0.1, 0.3 and 1. The criterion is mean validation trial–finger voltage RMSE after 25 seconds. The same-start control uses the chosen directional population model and selects its own signed-correction strength. The original sparse baseline uses its published selection procedure. All fold choices are written before scoring. [Fold membership and validation grid](../results/directional_calibration/selections.csv)

Each test participant supplies labels from trial 1 only. Trials 2–5 on both days supply 160 distinct test recordings, with 1,060 scoring timestamps per trial. Independent MVC references convert predictions to %MVC for scoring. Results weight participants equally after averaging across their trials and fingers. Intervals use 20,000 paired participant bootstrap samples, conditional on the fitted folds. The short-budget follow-up retained all 11,040 original trial–finger score rows and the original fold selections. [Evaluation code](../scripts/evaluate_directional_calibration.py)

## Web replay

The population models trained on participants 01–14, with settings selected on 15–17. Participant 20's day-one trial 1 supplies the editable force readings. Trial 5 supplies the replay EMG and independent force measurements. Its mean five-finger RMSE was 16.27% MVC before calibration, 15.90% after a five-second fit, and 9.58% after a 25-second fit. This was the largest 25-second improvement among the reference decoder’s 24 held-out trials. [Run the web app](../README.md#run-locally) · [Scores](../results/directional_calibration/scores.csv)

The flexor and extensor gain controls scale the eight inputs from each muscle group. A constant nonnegative gain scales the filtered signal, RMS and each time average by the same factor, so the model can recompute all five predictions directly from the stored EMG features.

## Fit a personal model

The example download includes raw recordings for the CLI and the web replay integration tests (about 80 MB). From the repository root, use Bash, `curl`, `shasum` and `uv` to fit the participant 18 profile on trial 1.

```sh
bash scripts/download_hyser.sh --example
uv run --python 3.12 scripts/calibrate_wearer.py \
  --model results/directional_calibration/calibrator.npz \
  --emg data/hyser/2.0.0/random_dataset/subject18_session1/random_raw_sample1 \
  --labels results/sparse_calibration/subject18_s1_t1_5hz.csv \
  --output /tmp/wearer.npz
```

The CSV columns are `emg_sample,thumb_v,index_v,middle_v,ring_v,little_v`. Each row gives five signed force-transducer voltages on the 2,048 Hz EMG sample clock. [Input contract and streaming API](sparse_calibration.md#calibration-interface)

Replay participant 18’s held-out trial 2 with the saved profile. With the bundled measurements, mean five-finger RMSE falls from 14.32 to 12.04% MVC. Add `--trace /tmp/forces.csv` to export the predictions and measurements.

```sh
uv run --python 3.12 scripts/predict_wearable.py \
  --model results/directional_calibration/calibrator.npz --profile /tmp/wearer.npz
```

## Reproduce the experiments

Download the raw Random trials and MVC recordings for both days, then retrain the reference and grouped models and regenerate the bundled recordings.

```sh
bash scripts/download_hyser.sh --wearable
uv run --python 3.12 scripts/evaluate_directional_calibration.py
```
