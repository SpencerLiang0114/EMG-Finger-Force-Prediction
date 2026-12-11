# Calibrating flexion and extension separately

With the same 16 electrodes and the same 125 fingertip readings, the directional decoder lowered day-two RMSE from **11.97 to 11.23% MVC**. Nineteen of 20 wearers improved. The paired reduction was **0.74 percentage points** (95% interval 0.53–0.95), or 6.2% relative to the original sparse calibrator. Each wearer calibrated afresh on each day. [Paired effects](../results/directional_calibration/paired.csv)

The 256-electrode pretrained Transformer + directional ridge has its own sparse-calibration study. With 25 seconds on returning wearers, the validation-selected update lowered day-two RMSE from 23.18 to 9.94% MVC across 20 wearers. [Dense hybrid calibration and replay](dense_calibration.md)

The interactive replay also limits how much a wearer’s readings change each direction. Its five- and 25-second fits use the same population decoder and have their own paired evaluation. [Web replay](#web-replay)

A separate 16-electrode hybrid combines the original directional fit with a causal Transformer. Its continuous per-finger α controls how much of the combined personal correction to retain. With α learned by rotating the validation trial, 25-second day-two RMSE was 10.94% MVC, compared with 11.09 for the original α grid. [Hybrid calibration study](hybrid_calibration.md)

## How the fit works

The force transducer reports one signed voltage per finger. A negative reading represents flexion and a positive reading represents extension. From each measured voltage $y$, form two targets, $\max(-y,0)$ and $\max(y,0)$. They describe the two directions of the measured net force. Individual muscle forces are unobserved.

The signed decoder fits one linear function of 48 causal EMG features per finger. The directional study fits two. The flexion head gives coefficients on extensor grids four times the ridge penalty of coefficients on flexor grids. The extension head reverses those penalties. All 16 electrodes contribute to both heads. Each measurement supplies targets for both directions of all five fingers.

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

Compared directly with skipping calibration, the prior floor raised five-second day-one mean error by 0.33 points and lowered day-two mean error by 0.60 points. Both paired intervals include zero. At 25 seconds the two penalty rules produced identical scores for every trial and finger. The downloadable calibrator uses this floor. The web replay also adjusts how much of each directional update it applies. [Paired results](../results/directional_calibration/paired.csv) · [Trial and finger scores](../results/directional_calibration/scores.csv)

## Evaluation

The five outer folds each train on 12 participants, select settings on four and score four. Method development used day-one participants 01–10 for fitting and 11–14 for exploratory comparisons, including nonlinear features and alternative direction encodings. Some of these people therefore also contribute to the grouped estimate. The two-head rule and fourfold penalty were fixed before running this comparison. Day two contributed no training data or model-selection scores. All results are from HySER.

For each fold, the new models select the population ridge penalty from 0.01, 0.1, 1 and 10 and the calibration strength from 0.001, 0.01, 0.03, 0.1, 0.3 and 1. The criterion is mean validation trial–finger voltage RMSE after 25 seconds. The same-start control uses the chosen directional population model and selects its own signed-correction strength. The original sparse baseline uses its published selection procedure. All fold choices are written before scoring. [Fold membership and validation grid](../results/directional_calibration/selections.csv)

Each test participant supplies labels from trial 1 only. Trials 2–5 on both days supply 160 distinct test recordings, with 1,060 scoring timestamps per trial. Independent MVC references convert predictions to %MVC for scoring. Results weight participants equally after averaging across their trials and fingers. Intervals use 20,000 paired participant bootstrap samples, conditional on the fitted folds. The short-budget follow-up retained all 11,040 original trial–finger score rows and the original fold selections. [Evaluation code](../scripts/evaluate_directional_calibration.py)

## Web replay

Participant 20’s trial 1 supplies the editable readings for each day. Trial 5 supplies the replay EMG and the independent force measurements. The comparison uses the same wearer and trial number on both days. Among 12 matched pairs in the reference set, this pair had the largest average drop in five-finger RMSE after the 25-second replay fit (7.00 MVC points on day one and 4.61 on day two). Of the five fingers on that pair, the index had the highest mean calibrated Pearson correlation with measured force across days (0.866 and 0.955). Each correlation uses the entire scored trace. Both plots open at 10.55 s and share a playhead and force scale. Trial 1 contained little extension of the little finger. On trial 5 the original fit predicted a maximum extension of 6.3% MVC, the revised fit reached 33.4%, and the sensor reached 49.1%. These maxima occur at different timestamps. Over the whole trial, little-finger RMSE was 26.84% MVC before calibration, 15.26 with the original fit and 13.04 with the revised fit. In the demo, the five-finger panel shows one instant and the error card scores the selected finger across all 1,060 timestamps. [Run the web app](../README.md#run-locally) · [Per-trial scores](../results/directional_calibration/replay_scores.csv)

The replay estimates a shared hand gain from the trial-1 predictions and measurements, with each finger scaled by its mean absolute training force. Each finger’s gain shrinks toward that shared estimate. Short fits also estimate an offset for each direction. Both estimates use a ridge penalty of 500. Each full electrode fit has 49 coefficients per direction. Its weight rises linearly from zero at 49 usable readings to full strength at 98. A reading at or above the mean training force for that direction contributes one unit of coverage. Smaller readings contribute the squared fraction of that force. Each direction receives its full share of the electrode fit at 20 units. This lets a well-sampled flexion update coexist with a conservative extension estimate on the same finger. Development used day-one recordings from participants 01–17. Each replay fit uses only the selected day’s trial-1 EMG and supplied force readings. [Replay fit](../scripts/replay_model.py)

| Participant 20, trial 5 | Before | After 5 seconds | After 25 seconds |
| --- | ---: | ---: | ---: |
| Day 1 RMSE (%MVC) | 16.27 | 15.79 | 9.27 |
| Day 1 MAE (%MVC) | 11.87 | 11.52 | 6.73 |
| Day 2 RMSE (%MVC) | 19.39 | 19.26 | 14.78 |
| Day 2 MAE (%MVC) | 15.33 | 15.22 | 11.06 |

All five fingers have lower whole-trial RMSE than the population model at both durations on both replay days. The five-second day-two little-finger MAE rises from 10.51 to 10.58% MVC. Individual timestamps can also move farther from the sensor. Across all 24 reference trials from participants 18–20, both five-finger mean errors fall on 24 trials at five seconds and 21 at 25 seconds. The broader grouped evaluation reuses development participants and is exploratory. [Evaluation](../scripts/evaluate_replay_calibration.py) · [Paired scores](../results/directional_calibration/replay_scores.csv)

The flexor and extensor gain controls in the replay scale the eight EMG inputs from each muscle group. Those controls change the input signal. The fitted gains described above scale model outputs. A constant nonnegative input gain scales the filtered signal, RMS and each time average by the same factor, so the replay can recompute all five predictions from the stored features.

### Replay fit across 20 wearers

Each participant calibrated on trial 1 each day. The table reports mean per-finger RMSE in % MVC across trials 2–5. The last column counts trials whose five-finger mean RMSE fell relative to the population model. The demo’s **Evidence** chart averages those four trials per wearer and shows a 95% interval for the mean reduction from 20,000 paired resamples of wearers.

| Session | Calibration | Population model | Original fit | Replay fit | Trials improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Day 1 | 5 s | 12.48 | 12.81 | 12.27 | 68/80 |
| Day 1 | 25 s | 12.48 | 10.89 | 10.93 | 67/80 |
| Day 2 | 5 s | 14.54 | 13.94 | 14.27 | 61/80 |
| Day 2 | 25 s | 14.54 | 11.23 | 11.23 | 76/80 |

Across both days, the 25-second replay fit lowers mean RMSE on 143 of 160 trials and mean MAE on 141. At five seconds the corresponding counts are 129 and 136. The CSV includes the split (`reference` or `grouped`), participant, day, trial, finger and calibration duration. Each row gives the same trial–finger pair’s population (`before_*`), original (`original_fit_*`) and revised (`rmse_pct_mvc`, `mae_pct_mvc`) scores. [Download the paired scores](../results/directional_calibration/replay_scores.csv)

## Fit a personal model

The CLI below exports a personal profile using the original directional ridge fit. The example download includes raw recordings for the CLI and the web replay integration tests (about 80 MB). From the repository root, use Bash, `curl`, `shasum` and `uv` to fit the participant 18 profile on trial 1.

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
uv run --python 3.12 scripts/evaluate_replay_calibration.py
```
