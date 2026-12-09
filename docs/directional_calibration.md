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

Five seconds provided only 22 usable readings. With the settings selected for 25 seconds, directional calibration scored 13.39 and 14.65% MVC across days, above the respective uncalibrated directional population means of 12.48 and 14.54. The 25-second result is the basis for using this method. [Short-budget comparison](../results/directional_calibration/paired.csv)

## Evaluation

The five outer folds each train on 12 participants, select settings on four and score four. Method development used day-one participants 01–10 for fitting and 11–14 for exploratory comparisons, including nonlinear features and alternative direction encodings. Some of these people therefore also contribute to the grouped estimate. The two-head rule and fourfold penalty were fixed before running this comparison. Day two contributed no training data or model-selection scores. All results are from HySER.

For each fold, the new models select the population ridge penalty from 0.01, 0.1, 1 and 10 and the calibration strength from 0.001, 0.01, 0.03, 0.1, 0.3 and 1. The criterion is mean validation trial–finger voltage RMSE after 25 seconds. The same-start control uses the chosen directional population model and selects its own signed-correction strength. The original sparse baseline uses its published selection procedure. All fold choices are written before scoring. [Fold membership and validation grid](../results/directional_calibration/selections.csv)

Each test participant supplies labels from trial 1 only. Trials 2–5 on both days supply 160 distinct test recordings, with 1,060 scoring timestamps per trial. Independent MVC references convert predictions to %MVC for scoring. Results weight participants equally after averaging across their trials and fingers. Intervals use 20,000 paired participant bootstrap samples, conditional on the fitted folds. A second run reproduced the score and selection tables, paired estimates and exported calibrator byte for byte. [Evaluation code](../scripts/evaluate_directional_calibration.py)

## Replay and reproduce

Launch the interview demo from the repository root.

```sh
uv run --python 3.12 scripts/replay_calibration.py
```

The reference models trained on participants 01–14 and selected settings on 15–17. The bundled example contains causal EMG features from participant 18's first two day-one recordings and two raw trial-2 electrode traces. Both models refit on the editable trial-1 measurements. Trial 2 supplies the prediction trace and reference forces for scoring. A constant nonnegative gain on an electrode scales its filtered signal, RMS and all three time averages by the same factor. The interactive gain controls use this property to recompute all five predictions. The app scores the original recorded input. [Guided walkthrough](http://127.0.0.1:8050/#present/acquire) · [HySER dataset and attribution](../README.md#dataset)

At 25 seconds, the fixed example scores **14.32% MVC before directional calibration, 13.69% with the original sparse fit, and 12.04% with the directional fit**. Switch to five seconds and refit to see how label coverage changes the result. The raw-record CLI exports the same profile and reproduces the held-out trace. [Raw-record commands](../README.md#fit-a-personal-model)

To regenerate the benchmark, reference calibrator and bundled replay from raw HySER files, run the following commands.

```sh
bash scripts/download_hyser.sh --wearable
uv run --python 3.12 scripts/evaluate_directional_calibration.py
```
