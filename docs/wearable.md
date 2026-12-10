# A 16-electrode decoder for a new wearer

The design decision is whether a wearable needs all four 8×8 electrode grids to estimate five finger forces. We retained four electrodes from each grid and ran a matched dense control through the same causal filter, feature extractor, regression model and calibration procedure. Both use recorded HySER signals. The bandwidth figures describe a device acquiring only the selected channels. HySER stores the original 256 channels interleaved. [HySER v2.0.0](https://physionet.org/content/hd-semg/2.0.0/) · [Decoder implementation](../scripts/wearable_decoder.py)

## Sensor budget and accuracy

Twenty participants each supplied four scoring trials on two separate days. Each person was held out of training and model selection for both days in their outer fold. Values below are mean trial–finger RMSE after 25 seconds of same-day calibration. Each participant has equal weight.

| Layout | Force features | Raw payload at 2,048 Hz, 16-bit | Day 1 RMSE (%MVC) | Day 2 RMSE (%MVC) |
| --- | ---: | ---: | ---: | ---: |
| 16 channels | 48 | 64 KiB/s | 11.14 | 11.87 |
| 256 channels | 768 | 1,024 KiB/s | 10.72 | 10.90 |

Using 16 channels increased error by **0.42 points** on day one (paired 95% interval −0.11 to +0.98) and **0.97 points** on day two (+0.62 to +1.35). The experiment measures the accuracy cost of this fixed electrode layout. Device power, wireless overhead and performance on a separately manufactured band remain open measurements. [Paired effects](../results/wearable/paired_effects.csv) · [Individual scores](../results/wearable/scores.csv)

## Calibration across days

| 16-channel condition | Day 1 RMSE (%MVC) | Day 2 RMSE (%MVC) | Day 1 MAE (%MVC) | Day 2 MAE (%MVC) |
| --- | ---: | ---: | ---: | ---: |
| Predict zero force | 13.24 | 15.56 | 9.55 | 10.85 |
| Population model | 12.69 | 14.49 | 9.41 | 10.55 |
| Five seconds of fresh labels | 12.92 | 14.15 | 9.48 | 10.25 |
| Predict the 25-second calibration mean per finger | 13.81 | 15.87 | 10.37 | 11.43 |
| Reuse day one’s 25-second profile | — | 14.75 | — | 10.91 |
| 25 seconds of fresh labels | **11.14** | **11.87** | **8.38** | **8.59** |
| Shift the fresh predictions by half a scored trial | 16.09 | 19.45 | 12.32 | 14.64 |

Recalibrating on day two reduced error by **2.87 points** compared with reusing day one’s profile (95% interval 1.81–4.14). Eighteen participants improved. The time-shift control circularly moves the five predicted traces together by 530 updates, preserving their values and breaking their alignment with the contractions. Correct alignment gave lower error for all 20 participants on both days. [Per-person comparisons](../results/wearable/paired_effects.csv)

### Where calibration fails

Five seconds gives 236 overlapping labeled histories. It helped only 9 of 20 participants on day one. With 25 seconds, 19 improved, but the remaining participant’s error rose **12.91 points**. As a result, the paired interval for the day-one mean change runs from −2.81 to +0.29 points. On day two, all 20 improved over the population model, with a mean change of −2.61 points (−3.31 to −1.97). Intervals resample the 20 paired participant differences 20,000 times with seed 17, conditional on the fitted folds. [Paired effects](../results/wearable/paired_effects.csv)

Participant 12’s day-one little-finger error rose from **27.54 to 87.39% MVC**. Voltage RMSE also rose, from 42.68 to 64.47 mV. Their little-finger extension reference was 51.14 mV against a cohort median of 247.63 mV, which magnifies errors in that direction. The shipped example uses the first participant and scoring trial of the original test split. It shows four fingers improving and the middle finger worsening from 13.46 to 16.02% MVC. [Trial scores](../results/wearable/scores.csv) · [Measured and predicted traces](../results/wearable/example.csv)

## Signal and calibration path

1. **Acquire.** Resolve each electrode by its WFDB name and convert samples to physical volts using the record header. The 16-channel layout uses rows 3 and 6 crossed with columns 3 and 6 on each of the distal/proximal extensor and flexor grids (ED, EP, FD, FP). Geometry is fixed before fitting. The model artifact records the order.
2. **Filter and pool.** Apply a causal fourth-order Butterworth bandpass design (20–450 Hz), followed by 50 Hz harmonic notches through 400 Hz with Q = 35. Each filter retains its state across packets. Compute RMS in successive 40-sample windows. For each electrode average the most recent three, the preceding six, and the preceding twelve RMS windows. The first estimate needs 840 samples (410.16 ms). Subsequent estimates advance by 40 samples (19.53 ms).
3. **Fit the population model.** Standardize the features using training data. Ridge regression predicts five signed transducer voltages with an intercept. Each training trial contributes the same 1,060 timestamps as the paper benchmark. Select the population penalty from 0.01, 0.1, 1 and 10 using validation voltage RMSE before calibration.
4. **Fit a personal profile.** Use the first 5 or 25 seconds of trial 1 (236 or 1,260 complete histories). Keep feature scaling fixed and fit a ridge correction to the weights and intercept. The prior is the population model. Choose a common penalty from 1, 10, 100 and 1,000 using validation voltage RMSE averaged across both budgets. Every budget starts from the population model. The force-label filter and resampler see only the chosen prefix.
5. **Predict and score.** Start a new stream for each scoring trial. Generate predictions using EMG alone. Score windows 120–1,179 against synchronized force targets. Independent finger- and direction-specific MVC measurements convert errors to %MVC for reporting. Native voltage metrics remain available, including MAE and trialwise R². The 16-channel model’s mean trial–finger R² in volts after 25 seconds was −0.46 on day one and −0.21 on day two. The corresponding medians were +0.23 and +0.33. On day one, participant 04’s thumb in trial 4 had 90 mV RMSE and R² of −110.77. Each trial–finger R² uses its own force variance. For a constant measured force the shared scorer records R² as undefined and still reports RMSE and MAE. [Evaluation code](../scripts/evaluate_wearable.py) · [Scoring definitions](cross_user_fir.md#protocol)

## Comparison with the research models

The reference split fits participants 01–14, selects settings on 15–17 and scores 18–20. The portable checkpoints come from this split. On the same 12 session-one test trials and timestamps, with 25 seconds of calibration, the 256-channel raw decoder scored **8.31% MVC**, Mamba with head adaptation **8.84%**, the 16-channel raw decoder **9.18%**, and affine FIR **10.63%**. Mamba’s number averages three seeds. At five seconds the earlier fixed-gain Mamba with a local correction scored **10.16%**, ahead of both raw decoders on this split. The fixed split has been used throughout the project. [Raw scores](../results/wearable/scores.csv) · [Mamba head and FIR](context_calibration.md) · [Five-second controls](five_second_calibration.md)

The 20-person experiment rotates five groups of four participants. In each fold, three groups train, the next held-out group in cyclic order validates, and the outer group tests. Only day-one recordings enter training and selection. Trials 2–5 supply evaluation targets on both days. The two layouts select their own penalties on identical validation participants. These are cross-validated estimates on HySER. Rerunning from the recordings in an empty output directory reproduced both reference checkpoints, all 13,800 score rows and the held-out example byte for byte. [Fold membership and full validation grid](../results/wearable/selections.csv)

## Using the decoder

For timestamped or intermittent fingertip readings, the sparse calibration interface exports a personal profile in this same decoder format. Its validation study compares 1, 5 and 20 Hz against the continuous 100 Hz protocol below. [Sparse calibration and input contract](sparse_calibration.md)

The model takes raw volts at 2,048 Hz in its stored electrode order. `first_sample` is the absolute index of the first sample in a packet. Returned indices mark the exclusive end of each completed window. A gap flushes the filter, partial window and feature history. Duplicate or overlapping samples and nonfinite inputs raise an error before the stream advances. [Decoder](../scripts/wearable_decoder.py) · [Regression tests](../tests/test_wearable.py)

```python
# With scripts/ on PYTHONPATH, using the --example data from the README.
from pathlib import Path
from wearable_decoder import EMGStream, ForceDecoder, read_emg

model = ForceDecoder.load(Path("results/wearable/decoder.npz"))
stream = EMGStream(len(model.electrodes))
directory = Path("data/hyser/2.0.0/random_dataset/subject18_session1")
raw = read_emg(directory, 2, model.electrodes, stop=2048)
for first_sample in range(0, len(raw), 64):
    ends, features = stream.push(raw[first_sample:first_sample + 64], first_sample)
    force_volts = model.predict(features)  # One row per end index, five ordered fingers.
```

The prediction command fits and saves profiles with the same API. Load a saved profile with `ForceDecoder.load(path)` and process subsequent trials with a fresh `EMGStream`. To run the dense model, pass `--model results/wearable/decoder_256.npz`. [Prediction command](../scripts/predict_wearable.py) · [Dataset and reproduction commands](directional_calibration.md#reproduce-the-experiments)

On an Apple M5 Pro, one raw 40-sample packet through filtering, features and prediction took **0.032 ms p95** for 16 channels and **0.130 ms p95** for 256 channels. Neither missed the 19.53 ms update deadline over 1,240 timed predictions per layout after 20 warm-ups. The input was in-memory recorded EMG. Signal acquisition, radio transport and actuator response are outside this timing. [Timing measurements](../results/wearable/latency.csv)
