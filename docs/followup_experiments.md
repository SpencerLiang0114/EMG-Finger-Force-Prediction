# Four follow-up experiments on HySER finger-force prediction

Random movement was the most effective 25-second calibration tested for predicting subsequent Random trials. The existing three-bin wearable decoder also had the lowest calibrated mean error at 25 seconds. On the separate within-person benchmark, learning a force offset moved ridge ahead of the Transformer.

The wearable experiments use 20 people, two recording days and 160 distinct held-out trials. In each of five folds, 12 people supply day-one training data, four different people supply day-one validation data, and four unseen people supply test recordings. Each test wearer supplies calibration on the same day unless a carried profile is specified. Every method scores the same 1,060 timestamps of Random trials 2–5. RMSE is averaged by trial and finger, then by person. Paired 95% percentile intervals resample 20 people with replacement (20,000 draws, seed 17). The intervals are conditional on these fitted folds. These are exploratory comparisons on the existing cohort. [Fold design](wearable.md) · [Dataset and acquisition](https://physionet.org/content/hd-semg/2.0.0/)

## 1. Guided and Random calibration at equal budgets

| Recording used for calibration | Seconds | Day 1 RMSE (%MVC) | Day 2 RMSE (%MVC) | Day 2 change vs Random, MVC points [95% interval] | Wearers better than Random on day 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random trial 1 | 25 | **10.89** | **11.23** | Reference | — |
| Index and middle moving in opposition | 25 | 11.62 | 13.97 | +2.73 [1.95, 3.69] | 0/20 |
| Five fingers moving together | 25 | 13.03 | 14.19 | +2.96 [1.98, 4.03] | 1/20 |
| Thumb, index and middle moving together | 25 | 13.09 | 14.86 | +3.63 [2.63, 4.67] | 0/20 |
| Thumb alone | 25 | 14.35 | 16.26 | +5.02 [3.96, 6.18] | 0/20 |
| Random trial 1 prefix | 5 | 12.81 | **13.94** | Reference | — |
| Opposing-finger phase | 5 | **12.40** | 14.69 | +0.75 [−0.06, 1.53] | 7/20 |
| Five-finger extension phase | 5 | 13.52 | 14.81 | +0.87 [0.07, 1.72] | 7/20 |
| Five-finger flexion phase | 5 | 13.46 | 15.51 | +1.56 [0.61, 2.55] | 6/20 |

The decoder, electrode layout and previously selected fold-specific penalties were fixed. Each fit used one continuous clip. Sampling five force vectors per second produced 125 readings and 122 usable pairs in 25 seconds, or 25 readings and 22 pairs in five seconds. Each clip started with an empty filter and history. The 5-second extension and opposition clips used seconds 5–10 of their recordings. Flexion used seconds 10–15. These phases replay slices of a longer recorded movement. Random trials 2–5 contributed only scoring targets. [All paired intervals](../results/guided_calibration/paired.csv) · [Trial scores](../results/guided_calibration/scores.csv)

**Recording identity matters.** The published description enumerates the movements in a different order from the force patterns in these release files. The runner uses repetition 1 of single-finger record 1 and N-DoF records 10, 11 and 15. Across the 40 wearer-days, record 10 had a median index–middle force correlation of −0.90. For record 11, thumb and middle correlated with index at +0.80 and +0.86. For record 15, all four other fingers had median correlations with index between +0.75 and +0.93. The five-finger trajectory reached both −5% and +5% MVC in 195 of 200 wearer–day–finger combinations, compared with 181 for Random. Covering both directions alone did not guarantee better transfer to free movement. [Measured support ranges and correlations](../results/guided_calibration/coverage.csv) · [Released N-DoF files](https://physionet.org/content/hd-semg/2.0.0/ndof_dataset/) · [Published task description, section II-C](https://physionet.org/static/published-projects/hd-semg/1.0.0/manuscript_author_version.pdf)

## 2. Within-person ridge with a learned intercept

| Model | RMSE (%MVC) | MAE (%MVC) |
| --- | ---: | ---: |
| Reproduced paper FIR | 8.5745 | 6.7458 |
| Nested ridge without intercept | 8.1819 | 6.4059 |
| Transformer | 7.4065 | 5.6547 |
| Nested ridge with intercept | **7.2486** | **5.6003** |

Learning the intercept reduced ridge error for all 20 participants, by 0.9333 MVC points on average [0.663, 1.232]. The original 0.7754-point Transformer advantage reversed. **Ridge with an intercept led by 0.1578 points [0.016, 0.309], with lower mean error for 13 of 20 participants.** The Transformer retained the lowest thumb error at 6.45% MVC versus 6.85% for intercept ridge. [Paired estimates](../results/within_subject_ridge_intercept_paired.csv) · [Per-finger results](reproduction.md#within-subject-neural-comparison)

Each of the 200 known-person, same-session test folds uses four training trials. Each inner fit learns scaling, PCA, design means and target means on three trials. The outer fit relearns them on four. The penalty grid and 1,060 scoring timestamps match the original ridge benchmark. An independent primal solve with an explicit constant column reproduced the selected penalty and all 15 held-out metrics for participant 01, day 1, trial 5 within 8 × 10⁻¹³. This comparison uses the released offline-filtered EMG. [Training specification](reproduction.md#ridge-fir-control) · [Fold scores](../results/within_subject_ridge_intercept.csv)

## 3. Individual regressions and electrode faults

With fresh 25-second Random calibration, mean error fell from 12.48 to 10.89% MVC on day one and from 14.54 to 11.23% MVC on day two. **One of 20 wearers had higher overall error on day one. On day two every wearer improved overall, while 11 of the 100 wearer–finger pairs got worse.** At five seconds, 50 of 100 pairs got worse on day one and 48 on day two. [All 400 individual comparisons, including both force directions and voltage errors](../results/wearable_faults/regressions.csv)

| Finger | Day 1 mean change (MVC points) | Day 1 wearers worse | Day 2 mean change (MVC points) | Day 2 wearers worse |
| --- | ---: | ---: | ---: | ---: |
| Thumb | −0.33 | 8/20 | −0.91 | 5/20 |
| Index | −1.85 | 4/20 | −3.22 | 2/20 |
| Middle | −3.87 | 2/20 | −5.34 | 1/20 |
| Ring | −3.23 | 0/20 | −4.91 | 0/20 |
| Little | +1.33 | 7/20 | −2.15 | 3/20 |
| All fingers | −1.59 | 21/100 pairs | −3.31 | 11/100 pairs |

Participant 12's day-one little-finger error rose from **23.28 to 87.48% MVC**, and from **41.45 to 65.20 mV**. The extension MVC reference was 51.14 mV, compared with 330.00 mV for flexion. Splitting the scored windows by measured force direction gave 18.14 to 86.02% MVC during flexion and 28.11 to 89.45% MVC during extension. The largest day-two regression was participant 13's thumb at +5.81 points.

![For each participant and finger on both days, change in held-out RMSE after calibration. Orange indicates higher error. Participant 12's day-one little finger increased by 64.2 points.](../results/wearable_faults/regressions.png)

**Electrode perturbations.** One simulation moved all 16 sampled sites one column within their respective recorded 8 × 8 grids. A second disconnected one site throughout a recording and repeated the experiment for each of the 16 possible sites. The missing-channel estimates average those 16 separate failures within participant. Masked training paired each clean training example with a copy having all three history bands of one random electrode set to zero. Both training methods used the same fold-specific penalties and personal update. [All site and wearer scores](../results/wearable_faults/scores.csv)

| Day 2 test condition | Clean training RMSE | Masked training RMSE | Masked minus clean, MVC points [95% interval] |
| --- | ---: | ---: | ---: |
| Intact montage, fresh 25 s | 11.23 | 11.24 | +0.01 [−0.05, 0.06] |
| Shift present throughout calibration and testing | 11.29 | 11.28 | −0.01 [−0.07, 0.03] |
| Shift appeared after calibration | 12.50 | 12.33 | −0.17 [−0.41, −0.02] |
| One channel missing throughout calibration and testing | 11.38 | 11.40 | +0.02 [−0.03, 0.06] |
| One channel lost after calibration | 13.40 | 13.07 | −0.33 [−0.46, −0.20] |
| One channel missing, population model | 15.66 | 15.02 | −0.64 [−0.99, −0.32] |

Masking helped most when the model had no fresh force readings under the fault. After same-day calibration on the intact montage, masking reduced the missing-channel error for all 20 day-two wearers. Fresh calibration with the channel already missing gave similar means for the two training methods. These simulations use recorded neighboring voltages and a flat disconnected channel. [Both days, including carried day-one profiles](../results/wearable_faults/paired.csv)

## 4. Temporal models on the wearable inputs

All models received the same 16 raw electrodes, causal filters, 21 RMS blocks, label timestamps and directional readout. The current head averages the latest 3, preceding 6 and earliest 12 blocks per electrode. Full-history ridge receives all 336 values in chronological order. The temporal CNN learns three 21-tap convolution filters per electrode followed by GELU, returning 48 features. Its population training used seed 17, 15 epochs and a temporary linear readout for the ten force directions. The filters were then frozen. Each new feature representation selected population ridge and calibration strengths on day-one validation wearers using the same 25-second voltage RMSE objective and grid as the current head. [Training and inference code](../scripts/evaluate_wearable_temporal.py) · [Validation scores](../results/wearable_temporal/selections.csv)

| Model | Day 1, 0 s | Day 1, 5 s | Day 1, 25 s | Day 2, 0 s | Day 2, 5 s | Day 2, 25 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current three-bin head | 12.48 | 12.81 | **10.89** | 14.54 | 13.94 | **11.23** |
| Ridge on 21 ordered blocks | 12.38 | **12.48** | 11.24 | **14.13** | **13.76** | 11.76 |
| Causal temporal CNN | **12.37** | 12.78 | 11.50 | 14.28 | 14.13 | 11.75 |

Entries are mean RMSE in %MVC. Before calibration, full-history ridge improved on the day-two three-bin head by 0.41 MVC points [0.09, 0.82]. After 25 seconds the three-bin head led full-history ridge by 0.52 points [0.28, 0.78] and the CNN by 0.52 [0.16, 0.86]. The two full-history models differed by less than 0.01 points on day two at that budget (CNN minus ridge interval −0.40 to +0.34). [All paired comparisons](../results/wearable_temporal/paired.csv)

| Day 2 after 25 s | False force, resting finger (%MVC) | False force, whole hand resting (%MVC) | Detected reference onsets | Mean delay of matched onsets | Mean peak attenuation (MVC points) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three-bin head | 4.03 | 1.42 | 1,270/2,350 (54.0%) | 22.1 ms | 6.59 |
| Full-history ridge | 3.98 | 1.40 | 1,262/2,350 (53.7%) | 41.4 ms | 5.75 |
| Temporal CNN | 4.22 | 1.55 | 1,225/2,350 (52.1%) | 51.1 ms | 6.47 |

False force is the mean absolute predicted force when the measured finger was within ±2% MVC. Whole-hand rest requires all five fingers to meet the threshold simultaneously, which occurred at 1,077 day-two timestamps. An onset requires three consecutive updates at or beyond 5% MVC in the same direction after a new three-update rest. The transition must begin within 25 updates of leaving rest. A predicted crossing must hold for three updates in the correct direction, begin between 12 updates early and 25 late, and begin before the reference bout ends. Matching uses the closest eligible crossing in order, once per event. Delay is positive for a late prediction and averages matched events. Peak attenuation is the measured directional peak minus the largest predicted force in that direction during the same bout, averaged over **all** eligible reference events. These timing estimates are relative to synchronized, offline-smoothed force. [Endpoint definitions](../scripts/force_events.py) · [Response measures for both days and all budgets](../results/wearable_temporal/response.csv)

The history takes **410.16 ms** to fill and predictions update every **19.53 ms**. Desktop p95 compute per 40-sample packet was 0.038 ms for the three-bin head, 0.042 ms for ordered ridge and 0.169 ms for the CNN on an Apple M5 Pro CPU. Each measurement includes filtering, feature extraction and prediction on 1,240 steady-state packets from participant 18. Physical device latency requires an on-device recording. [Packet timings](../results/wearable_temporal/latency.csv)

## Reproduce

Run from the repository root. The first two downloads supply the existing offline and wearable benchmarks. The third verifies the 160 prescribed raw EMG and force recording pairs used for calibration (40 wearer-days × four tasks).

```sh
bash scripts/download_hyser.sh --paper
bash scripts/download_hyser.sh --wearable
bash scripts/download_hyser.sh --guided
uv run --python 3.12 scripts/evaluate_guided_calibration.py
uv run --python 3.12 scripts/within_subject_ridge.py --intercept
uv run --python 3.12 scripts/evaluate_wearable_faults.py
uv run --python 3.12 scripts/report_calibration_regressions.py
uv run --python 3.12 scripts/evaluate_wearable_temporal.py
```

All 2,643 distinct files in the three download manifests passed SHA-256 verification. The Random calibration and three-bin wearable controls reproduced every corresponding stored trial–finger RMSE in volts and %MVC within 10⁻⁹. Two full runs produced byte-identical guided scores and paired comparisons, and byte-identical temporal scores, validation selections, paired comparisons and response metrics. All 59 tests in the published revision passed. [Control and alignment tests](../tests/test_followup_experiments.py)
