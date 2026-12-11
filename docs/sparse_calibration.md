# Calibrating five-finger force from sparse measurements

The earlier 16-electrode decoder needed a continuous, synchronized 100 Hz force recording from a new wearer. This experiment asks whether a wearer can provide occasional fingertip measurements and export the same small prediction model. The engineering target was at least fivefold fewer measured force vectors over 25 seconds, with a maximum increase of 0.5 percentage points in mean %MVC RMSE on each recording day. The primary schedule was fixed at 5 Hz before scoring. The web replay uses this sampling schedule with a directional fit that adapts to the movements observed. [Original continuous protocol](wearable.md) · [Experiment code](../scripts/evaluate_sparse_calibration.py) · [Web replay fit](directional_calibration.md#web-replay)

## Measurement budget and elapsed time

At 5 Hz the fit received **125 readings in place of 2,500**, a 20× reduction. Three readings fell inside the initial EMG warm-up, leaving 122 paired observations. The original continuous-label fit produced 1,260 aligned targets from its 2,500 readings. Both methods used the same 25-second support recording, 16 raw EMG channels and scoring trials. The prediction rate remained 51.2 Hz.

| Force sampling over 25 s | Readings | Day 1 RMSE (%MVC) | Change vs continuous, paired 95% interval | Day 2 RMSE (%MVC) | Change vs continuous, paired 95% interval |
| --- | ---: | ---: | --- | ---: | --- |
| Continuous, 100 Hz | 2,500 | 11.14 | Reference | 11.87 | Reference |
| 20 Hz | 500 | 11.26 | +0.12 [+0.01, +0.24] | 11.90 | +0.03 [−0.13, +0.20] |
| **5 Hz** | **125** | **11.28** | **+0.13 [−0.01, +0.28]** | **11.97** | **+0.10 [−0.08, +0.28]** |
| 1 Hz | 25 | 11.99 | +0.85 [+0.42, +1.24] | 13.43 | +1.56 [+1.02, +2.13] |

The upper bound of the 5 Hz interval fell below the 0.5-point margin on both days. At 1 Hz, both upper bounds exceeded the margin. Intervals resample 20 paired participant differences, conditional on the trained folds. The margin is an engineering choice for this comparison. [Participant-paired estimates](../results/sparse_calibration/paired.csv)

![Paired error change for three force-reading budgets over 25 seconds and the mean error when 125 readings are collected across five or 25 seconds](../results/sparse_calibration/sampling.png)

**Duration control.** After freezing the primary pipeline, we compared two schedules with 125 raw readings, the same three warm-up readings and 122 distinct usable EMG windows apiece. The short schedule placed the usable readings between 0.60 and 4.99 seconds. The regular schedule spread them from 0.60 to 24.80 seconds. Spreading the readings reduced day-one RMSE from 13.46 to 11.28 (−2.19 points, paired 95% interval −3.07 to −1.28) and day-two RMSE from 14.99 to 11.97 (−3.02 points, −3.77 to −2.28). Eighteen participants improved on day one and all 20 on day two. Both schedules used the same feature extractor, population model, regularization and scoring timestamps. [Equal-budget results](../results/sparse_calibration/schedule.csv)

## What the prior contributes

The population decoder standardizes 48 causal EMG features and predicts five signed voltages with a linear head. Personalization estimates a correction to that head. For each finger, it minimizes squared error on the observed pairs plus a coefficient penalty. An ordinary ridge prior penalizes all directions equally. The learned prior gives a smaller penalty to directions in which training wearers' coefficients varied.

To learn the prior, fit one anchored ridge head per training participant using day-one trials and penalty 0.01 times that participant's window count. Center the fitted coefficient vectors across participants. For each finger, scale its covariance to mean eigenvalue one, mix it with 25% identity and invert it. This keeps all directions estimable with 12 training participants in an outer fold. The intercept is the 49th coefficient.

Validation compares both priors and four strengths (0.001, 0.01, 0.1 and 1) by mean voltage RMSE after 25 seconds at 5 Hz. Ordinary ridge won three of the five outer folds. The learned prior won two and the separate 14/3/3 reference split that supplies the portable calibrator. Holding each prior family fixed and selecting its strength on validation gave these outer-fold results. [Validation choices](../results/sparse_calibration/selections.csv) · [Trial and finger scores](../results/sparse_calibration/scores.csv)

| Calibration prior at 5 Hz | Day 1 RMSE (%MVC) | Day 2 RMSE (%MVC) |
| --- | ---: | ---: |
| Ordinary ridge | 11.21 | 11.90 |
| Learned across wearers | 11.46 | 11.96 |
| Prior chosen on validation in each fold | 11.28 | 11.97 |

Ordinary ridge achieved the lowest average error on both test days. The reported primary result keeps each fold's original validation choice. Against the population decoder, the selected 5 Hz profile improved 18 of 20 people on day one and all 20 on day two. Participant 12's day-one RMSE increased by 12.52 points after personalization. The paired margin describes the cohort mean. [Original failure analysis](wearable.md#where-calibration-fails) · [Individual scores](../results/sparse_calibration/scores.csv)

## Calibration interface

This study uses the signed calibrator at `results/sparse_calibration/calibrator.npz`. The [directional calibrator](directional_calibration.md) accepts the same inputs. Pass the signed artifact with `--model` to reproduce the results below.

The command accepts a raw WFDB EMG record and a sparse force CSV. Each CSV row holds a nonnegative integer EMG sample index and five measured transducer voltages. Timestamps must increase strictly. Electrode names, order, rate and units are checked against the model. The included file contains actual readings from participant 18, session 1, trial 1, sampled on the 2,048 Hz EMG clock. [Measurement CSV](../results/sparse_calibration/subject18_s1_t1_5hz.csv) · [Runnable command](directional_calibration.md#fit-a-personal-model)

```text
emg_sample,thumb_v,index_v,middle_v,ring_v,little_v
```

For a packet source, put `scripts/` on `PYTHONPATH` and start one session per wearer. A packet covers sample indices from `first` through `first + len(raw_v) - 1`. Pass readings measured in that interval. Call `session.push(raw_v, first)` on packets without force measurements. The session matches each measurement to the most recent complete EMG window, at most 39 samples old. It discards readings inside the 840-sample warm-up, including after a gap. The population weights are shared across wearers.

```python
from sparse_calibration import CalibrationModel
from wearable_decoder import EMGStream

model = CalibrationModel.load("results/sparse_calibration/calibrator.npz")
session = model.start()
for first, raw_v, force_samples, five_forces_v in calibration_packets:
    session.push(raw_v, first, force_samples, five_forces_v)
profile = session.fit()
profile.save("wearer.npz")

stream = EMGStream(len(profile.electrodes))
for first, raw_v in prediction_packets:
    end_samples, features = stream.push(raw_v, first)
    force_volts = profile.predict(features)
```

For an augmented feature vector $z$ and a five-force residual $r$ relative to the population model, the fitter accumulates $G=\sum zz^T$ and $C=\sum zr^T$. These two arrays use 21,168 bytes for 16 electrodes at every recording length. With $n$ accepted readings, the coefficient correction for finger $f$ solves $(G+n\lambda P_f)\Delta w_f=C_f$, where $P_f$ is its prior precision. A fit can be exported mid-session and more readings added afterward. The 99.8 KiB calibration artifact holds the population weights and priors together. Each exported profile uses the standard 5.2 KiB decoder format. [Runtime](../scripts/sparse_calibration.py) · [Independent solver and packet tests](../tests/test_sparse_calibration.py)

## Evaluation and reproduction

Five participant-grouped folds each use 12 people for training, four for validation and four for testing. Training and selection use day one only. Each test person supplies measurements from trial 1 separately on each day. Trials 2–5 supply 1,060 scoring timestamps each. Independent finger- and direction-specific MVC references convert evaluation errors to %MVC. The sparse path reads the scheduled raw force samples directly. Its fit has no dependency on the dense label filter or omitted force measurements.

The primary metric averages trial–finger RMSE within each person, then weights people equally. Paired 95% intervals use 20,000 participant bootstrap resamples with seed 17. The downloadable calibrator uses the separate reference split, with participants 01–14 for training and 15–17 for selection. All six metrics in the 2,760 continuous-label and population control rows reproduce the existing 16-channel results. The 14,720 score rows cover the reference and grouped protocols. [Full results](../results/sparse_calibration/scores.csv)

```sh
bash scripts/download_hyser.sh --wearable
uv run --python 3.12 scripts/evaluate_sparse_calibration.py
uv run --python 3.12 scripts/report_sparse_calibration.py
```

The experiment subsamples a synchronized laboratory force sensor. A physical low-rate sensor's noise, clock offset and calibration time on a wearer require hardware measurements. The reported force units are transducer volts and %MVC.
