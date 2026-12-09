# Cross-user FIR with few-shot calibration

On three unseen HySER participants, mean finger-force RMSE fell from **18.65% MVC** before calibration to **11.00% MVC** after five labeled seconds. That is a **7.65 percentage-point reduction**, or **41.0%** of the zero-shot mean. All three participants improved. Extending calibration from 5 to 25 seconds lowered the mean by a further 0.37 points. [Trial and finger scores](../results/cross_user_fir.csv)

## Held-out test results

Each row scores the same 12 trials from participants 18–20. For each trial and finger, RMSE and MAE summarize 1,060 predictions. The table averages those metrics equally across four trials, five fingers and three participants. R² uses the force variance within each trial and finger. Calibration windows are counts per participant.

| Labeled time | Calibration windows | RMSE (%MVC) | Reduction from 0 s (points) | RMSE (V) | MAE (V) | Mean R² in volts |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 s | 0 | 18.65 | — | 0.06643 | 0.05139 | −1.216 |
| 1 s | 31 | 12.42 | 6.23 | 0.06254 | 0.04823 | −0.711 |
| 5 s | 236 | 11.00 | 7.65 | 0.05413 | 0.03907 | 0.035 |
| 10 s | 492 | 10.75 | 7.90 | 0.05257 | 0.03646 | 0.130 |
| 25 s | 1,260 | 10.63 | 8.02 | 0.04978 | 0.03606 | 0.175 |

### Participant RMSE (%MVC)

| Participant | 0 s | 1 s | 5 s | 10 s | 25 s | Reduction at 5 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 20.00 | 14.14 | 13.89 | 13.81 | 14.00 | 30.6% |
| 19 | 15.33 | 10.12 | 8.16 | 8.43 | 8.37 | 46.7% |
| 20 | 20.63 | 13.01 | 10.95 | 10.01 | 9.52 | 46.9% |

Participant 20 accounted for the additional mean improvement from 5 to 25 seconds. RMSE rose slightly for participants 18 and 19 over that interval. The mean of the three participants’ individual five-second percentage reductions was 41.4%.

On these exact participants, trials and timestamps, the within-subject FIR scored **6.78% MVC**. That comparison fits four complete trials from the same participant and session directly to MVC-normalized force for each held-out trial. The **8.57% MVC** reproduction averages all 20 participants across both sessions. [Within-subject fold scores](../results/random_fir_folds.csv) · [Reproduction protocol](reproduction.md)

## Protocol

1. **Train on participants 01–14.** Use all five Random trials from session 1. Fit standardization and 200-component PCA on their EMG features. The FIR predicts five force-transducer voltages from the current window and 20 past windows. Each training or scoring trial uses the paper’s 100-window trim at each end and its own history. On the 74,200 training rows, the 0.05 relative singular-value cutoff retained 148 of 4,200 directions. The runner accumulates the training cross-products one trial at a time and applies the cutoff to the squared singular values. [FIR implementation](../scripts/cross_user_fir.py) · [Shared preprocessing](../scripts/reproduce_random.py)
2. **Calibrate on a prefix of trial 1.** Start from the frozen FIR at each budget. Pair its predictions with the five measured voltages from the beginning of that participant’s recording. Filter and resample only force readings inside the prefix. Use complete 40-sample EMG windows and start calibration predictions once 21 windows are available (0.410 s). This uses the released, offline-preprocessed EMG. [HySER v2.0.0](https://physionet.org/content/hd-semg/2.0.0/)
3. **Select one penalty on participants 15–17.** Per finger, fit a gain and offset that adjust the FIR voltage prediction. Express voltages in units of that finger’s training-set force standard deviation. Minimize summed squared calibration error plus a penalty on squared distance from unit gain and zero offset. Select the penalty by mean RMSE in volts across validation trials 2–5, weighting each participant, finger and calibration budget equally. Penalties 1, 10, 100 and 1,000 gave 0.07058, **0.06935**, 0.06960 and 0.07372 V. Use **10** for every test participant and budget.
4. **Score participants 18–20.** Evaluate the frozen zero-shot and calibrated predictors on trials 2–5. Independent session-1 MVC recordings enter only at scoring. Convert each predicted voltage to %MVC using its finger’s flexion or extension MVC according to sign. For the measured %MVC target, normalize the recorded force before filtering and windowing, as in the within-subject reproduction. Native voltage metrics use the filtered, windowed voltage target.

## Reproduce

Run from the repository root. The downloader verifies the benchmark files and reuses the local copies.

```sh
bash scripts/download_hyser.sh --paper
uv run --python 3.12 scripts/cross_user_fir.py
```

The [output CSV](../results/cross_user_fir.csv) contains 600 rows covering validation and test participants, four scored trials, five fingers and five calibration conditions. Each row includes the sample counts, calibration penalty, RMSE, MAE and R² in both scoring units.
