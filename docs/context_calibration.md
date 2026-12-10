# EMG history length and neural head calibration

With 25 labeled seconds, the 21-window Mamba reached **8.84% MVC RMSE** after fitting its output head, down from **13.82%** zero-shot and **10.09%** with affine calibration. It beat the calibrated FIR on all three test participants at this budget. At five seconds, FIR had the lowest test RMSE at **11.00% MVC**. [Participant results](../results/context_summary.csv)

## Held-out calibration

The neural rows use each architecture's validation-selected context. Each cell is mean test RMSE in %MVC on the same 12 trials. The zero-shot column is the common starting point for both calibration methods.

| Model and calibration | 0 s | 1 s | 5 s | 10 s | 25 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIR, affine | 18.65 | 12.42 | **11.00** | 10.75 | 10.63 |
| Ridge FIR, affine | 13.03 | 12.77 | 12.12 | 11.92 | 11.68 |
| Mamba, 21 windows, affine | 13.82 | 13.68 | 13.30 | 11.51 | 10.09 |
| Mamba, 21 windows, head | 13.82 | 13.23 | 12.76 | 10.75 | **8.84** |
| Transformer, 50 windows, affine | 13.88 | 13.88 | 13.59 | 12.30 | 10.72 |
| Transformer, 50 windows, head | 13.88 | 13.39 | 12.91 | 11.41 | 9.17 |

Mamba's 25-second head RMSE was **12.21, 7.14 and 7.18% MVC** for participants 18, 19 and 20. Its affine errors were 12.87, 9.08 and 8.32%. Averaging the individual reductions from zero-shot gives **36.5%** for head calibration. Across the three seeds, mean head RMSE ranged from 8.8398 to 8.8423% MVC. In transducer units the mean RMSE was 40.03 mV, MAE was 28.62 mV, and mean trial–finger R² was 0.347. [Per-trial and per-finger metrics](../results/context_calibration.csv) · [FIR controls](cross_user_models.md)

## Context length

| Model | EMG windows | Zero-shot validation RMSE (mV) | Zero-shot test RMSE (mV) | Zero-shot test RMSE (%MVC) |
| --- | ---: | ---: | ---: | ---: |
| Mamba | **21** | **67.11** | 66.37 | 13.82 |
| Mamba | 50 | 67.47 | 68.19 | 14.03 |
| Mamba | 100 | 67.43 | 70.73 | 14.54 |
| Transformer | 21 | 66.69 | 60.74 | 12.81 |
| Transformer | **50** | **65.69** | 68.20 | 13.88 |
| Transformer | 100 | 69.45 | 71.04 | 14.31 |

Validation selected 21 windows for Mamba and 50 for the Transformer. On the three test participants, both models had their lowest zero-shot error at 21 windows. For the Transformer, the 1.00 mV validation advantage at 50 windows reversed to a 7.47 mV disadvantage on test. All 3,600 zero-shot and affine trial–finger rows from the original 21-window neural comparison reproduced exactly across all six metrics. [Validation selections](../results/context_selection.csv)

![Validation RMSE by history length and held-out calibration RMSE by labeled seconds for Mamba and the Transformer](../results/context_calibration.png)

Shading spans the three training seeds in the validation panel. Each test curve averages the three held-out participants. The dashed curve is the same 21-window FIR control in both panels.

## CPU inference and replay

On the Apple M5 Pro, batch-one 95th-percentile prediction times were **0.89 ms** for the selected Mamba and **0.23 ms** for the selected Transformer. The slowest configuration, 100-window Mamba, took 1.74 ms. Feature extraction plus PCA took 0.051–0.053 ms per update, timed separately. The EMG update interval is 19.53 ms. Each operation had 20 warm-up calls and 200 timed calls. These timings use the released, offline-preprocessed EMG. [First-call, median and 95th-percentile latency](../results/context_latency.csv)

The five-second validation choice was the **50-window Transformer with affine calibration**. On the fixed replay trial (participant 18, session 1, trial 2, seed 17), mean five-finger RMSE went from **15.58 to 15.31% MVC**. The trace includes the measured force and both predictions for every finger at 1,060 timestamps. [Five-second trace](../results/replay_predictions.csv) · [Fitted profile](../results/replay_profile.npz) · [Transformer checkpoint](../results/context_models/transformer_50_17.pt)

A second export illustrates **25-second Mamba head calibration** on the same participant, trial and seed. Mean five-finger RMSE fell from **15.75 to 13.45% MVC**. Thumb error fell from 21.85 to 11.21%, while ring and little finger errors increased. A second evaluation from the saved checkpoints reproduced the full score and selection CSVs byte for byte. [25-second trace](../results/replay_25s_predictions.csv) · [Fitted head update](../results/replay_25s_profile.npz) · [Mamba checkpoint](../results/context_models/mamba_21_17.pt)

## Experiment

Does a longer EMG history improve zero-shot force prediction on a new person? With the encoder frozen, how does refitting the five-output linear head compare with fitting a gain and offset for each finger?

The experiment uses the original session-1 participant split. Participants 01–14 train the models, 15–17 select the checkpoints and calibration settings, and 18–20 provide the test scores. Calibration uses the start of trial 1. Every score uses trials 2–5. The [21-window comparison](cross_user_models.md) supplies the FIR and ridge controls.

| EMG windows | History (s) | 1 s labels | 5 s labels | 10 s labels | 25 s labels |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 21 | 0.410 | 31 | 236 | 492 | 1,260 |
| 50 | 0.977 | 2 | 207 | 463 | 1,231 |
| 100 | 1.953 | Unavailable | 157 | 413 | 1,181 |

The two examples available at 50 windows and one labeled second share 49 EMG windows.

Training and scoring use the same 1,060 target windows per trial for all three contexts, indices 120–1,179 inclusive (zero-based). Each history ends at its target. For the first target, the respective histories start at indices 100, 71 and 21 of that trial. This keeps the original 21-window benchmark intact. All histories reset at the trial boundary. Calibration starts at the beginning of its own trial and filters the force labels inside each available prefix.

Each architecture uses the original 15-epoch schedule and seeds 17, 29 and 43. The lowest zero-shot validation RMSE in volts selects the checkpoint for each fit. Mean zero-shot validation RMSE across seeds selects one context per architecture. All three prespecified contexts receive test scores after selection.

For **affine calibration**, fit a gain and offset near one and zero for each finger. For **head calibration**, freeze the encoder and its final LayerNorm. Fit an additive correction to the pretrained 64 × 5 weight matrix and five biases by ridge regression on standardized voltage residuals. The penalty applies to both weight and bias changes. Each budget starts from the pretrained model. Each model, context and seed selects one penalty per method from 1, 10, 100 and 1,000 using validation voltage RMSE, averaged equally across supported nonzero budgets, participants, trials and fingers.

Test RMSE and MAE are computed per trial and finger in transducer volts and percent of maximum voluntary contraction (%MVC). Each R² uses that trial and finger's force variance. Independent test MVC recordings enter at scoring. For each participant, average across trials, fingers and seeds, then calculate the percentage reduction in RMSE from their zero-shot baseline. The reported mean reduction weights participants equally.

The five-second replay uses the selected neural context and method with the lowest five-second validation voltage RMSE across seeds. Both replay exports use seed 17, participant 18 and trial 2. Their timestamps mark the end of each observed EMG window. The same trial supplies the measured, zero-shot and calibrated traces.

## Reproduce

Run from the repository root with the [paper dataset](reproduction.md#reproduce-the-paper).

```sh
uv run --python 3.12 scripts/train_context_models.py
uv run --python 3.12 scripts/evaluate_context_models.py
uv run --python 3.12 scripts/plot_context_results.py
uv run --python 3.12 scripts/within_subject_ridge.py
```

The training command saves the training-set PCA, feature and target scaling, and all 18 validation-selected checkpoints in [context_models](../results/context_models/). Add `--resume` to continue an interrupted run on the same dataset. The evaluation command records the validation choices before reading the test trials. Its CSV contains 18,000 scored trial–finger conditions and 1,440 rows marking the unavailable one-second, 100-window condition. The ridge command separately runs the 200 within-subject folds.
