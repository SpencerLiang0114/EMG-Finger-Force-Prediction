# Five-second force calibration with the original Mamba head

The local EMG correction reduced mean session-1 test RMSE by **0.84 percentage points of MVC (7.6%)** from the five-second FIR. All three test participants improved. On session 2, the same settings reduced RMSE by **1.28 points (7.8%)** on average. Two of the three participants improved. Both Mamba experiments used the original 21-window, seed-17 checkpoint. [Original checkpoint](../results/context_models/mamba_21_17.pt) · [Trial and finger scores](../results/local_calibration.csv)

| Method | New-user labels | Validation, session 1 | Test, session 1 | Repeat test, session 2 |
| --- | ---: | ---: | ---: | ---: |
| FIR with affine calibration | 5 s | 15.23 | 11.00 | 16.49 |
| Original Mamba output × 0.5 | 0 s | 13.32 | 10.21 | 15.37 |
| Mamba × 0.5 + local EMG correction | 5 s | 13.27 | **10.16** | **15.21** |

Values are mean per-trial, per-finger RMSE in %MVC, with equal weight per participant. Most of the gain over FIR came from scaling Mamba's output. The five-second labels reduced RMSE by a further **0.048** points on the first test and **0.161** on the second. Test MAE for the local correction was 7.62 and 11.51% MVC, compared with 8.39 and 12.28% for FIR. FIR retained the higher mean trial–finger R² in volts on both sessions. [All six metrics](../results/local_calibration.csv)

| Test participant | Session 1 FIR | Session 1 local | Session 2 FIR | Session 2 local |
| --- | ---: | ---: | ---: | ---: |
| 18 | 13.89 | 12.16 | 18.98 | 17.70 |
| 19 | 8.16 | 7.87 | 10.46 | 11.38 |
| 20 | 10.95 | 10.47 | 20.04 | 16.54 |

## Calibration and evaluation

Mamba and FIR were trained on participants 01–14 in session 1. Participants 15–17 in session 1 supplied the validation scores. Each calibration used the first five seconds of trial 1, with 236 complete histories. The force filter and resampler used only the labels inside that prefix. Every method predicted the same 1,060 timestamps in each of trials 2–5. Independent MVC recordings supplied the scoring units. The matched session-1 FIR scores reproduced the saved benchmark on every trial and finger. [FIR protocol](cross_user_fir.md) · [Benchmark scores](../results/cross_user_fir.csv)

The local method starts with a fixed gain on Mamba's five predicted voltages. For each calibration window, it stores the average of its 21 PCA tokens and the difference between the measured force and the scaled prediction. Gaussian kernel ridge regression estimates a correction from those paired examples. A test window with a similar EMG pattern receives a larger contribution from nearby calibration examples. Far from the calibration examples, the correction tends to zero. The original encoder, output head and training-set PCA stay frozen. [Implementation](../scripts/evaluate_local_calibration.py)

Validation compared gains of 0, 0.5 and 1, Gaussian bandwidth multipliers of 0.33, 1 and 3, and ridge penalties of 0.01, 1 and 10. Five-second %MVC RMSE selected **gain 0.5, bandwidth multiplier 0.33 and penalty 1**. The bandwidth multiplier scales the square root of the median pairwise squared EMG distance within that participant's calibration prefix. [Validation grid](../results/local_calibration_selection.csv)

## Electrode shifts and test order

The first method taken to the session-1 test shifted each 8×8 electrode map, clipping at the edges of each array. Validation compared radii of one and two electrodes and ridge penalties of 1, 10, 100 and 1,000. It selected radius one and penalty 100. The fit combined nine original Mamba predictions with one weight per shift shared across all five fingers. This method scored **12.46% MVC on validation** and **11.71% on test**. The uniformly weighted shifts without new-user labels scored 13.93% and 12.79%. [Validation settings](../results/spatial_calibration_selection.csv) · [Spatial calibration scores](../results/spatial_calibration.csv)

The local EMG method and its settings were identified on validation before the spatial test. It was scored as a follow-up after the session-1 spatial and fixed-gain results were available. Session 2 then tested the fixed local method on different recordings from participants 18–20. Each participant calibrated afresh from session 2 trial 1.

## Reproduce

Run from the repository root with the paper dataset and saved checkpoint. The local runner refits the original FIR on participants 01–14. Both runners write their validation choices before opening the test recordings. A second run reproduced both selection grids and both trial-score files byte for byte. [Dataset setup](reproduction.md#reproduce-the-paper)

```sh
uv run --python 3.12 scripts/evaluate_local_calibration.py
uv run --python 3.12 scripts/evaluate_spatial_calibration.py
```

## Training a shared head for five-second calibration

This variant fits a shared output head for the existing 21-window Mamba encoder (seed 17). Each of the 70 session-1 recordings from participants 01–14 takes a turn supplying five seconds of paired EMG and force. The other four recordings from that participant supply the training targets. The fit gives equal weight to squared force error before and after calibration, in per-finger standardized units.

Participants 15–17 provided validation and 18–20 provided the test. Each participant supplied 236 calibration windows from the first five seconds of trial 1. Both heads were scored at the same 1,060 timestamps in each of trials 2–5. The table reports mean per-finger RMSE in %MVC, with equal weight per participant.

| Starting head | Calibration penalty | Validation, 0 s | Validation, 5 s | Test, 0 s | Test, 5 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Mamba | 100 | 14.48 | 15.23 | 13.78 | 12.97 |
| Head trained for five seconds | 100 | 14.77 | 15.46 | 14.48 | 13.78 |
| Original Mamba, previously selected penalty | 10 | 14.48 | 15.01 | 13.78 | 12.31 |

At the matched penalty of 100, the new head increased five-second test RMSE on all three participants, by 0.64, 1.01 and 0.76 percentage points of MVC respectively. Mean test MAE also rose from 9.73 to 10.28% MVC. The original Mamba head remains the better of the two starting heads on this split. [Per-trial and per-finger scores](../results/calibration_head.csv)

Run the comparison from the saved checkpoints.

```sh
uv run --python 3.12 scripts/evaluate_calibration_head.py
```

To refit the new head, run `uv run --python 3.12 scripts/train_calibration_head.py`. Load it with `load_calibration_head()` from the training script. Use the existing preprocessing and target scales for prediction. To personalize the model, use its hidden states and its own initial predictions with `fit_profile("head", observations, target_sd, penalty=100)`. [Training script](../scripts/train_calibration_head.py) · [Learned output head](../results/context_models/mamba_21_17_5s_prior.pt) · [Calibration implementation](../scripts/evaluate_context_models.py)
