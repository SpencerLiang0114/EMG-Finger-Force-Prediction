# EMGForce research plan

Can a causal sequence model estimate five finger forces more accurately than a linear finite impulse response (FIR) model on a new user? How much of the error can a short, labeled calibration trial recover?

## Experiment A · Within-subject benchmark

Within each subject and session, train on four complete Random trials and predict the fifth. Rotate the held-out trial five times. The linear FIR run obtained **8.5745% MVC RMSE** across both sessions for all 20 people, matching the **8.57% MVC** reported in Table VII of Jiang et al. This gives the other models a baseline for prediction on a familiar user. [Paper](https://doi.org/10.1109/TNSRE.2021.3082551) · [Reproduction protocol and results](reproduction.md)

On the same 200 folds, ridge FIR scored 8.1819% MVC, Mamba 9.0993% and the causal Transformer 7.4065%. Ridge selected its penalty within each training fold. Both neural models started with fresh weights in every fold. [Within-subject results](reproduction.md#within-subject-neural-comparison)

All four models share the same input representation. Compute 256-channel RMS, waveform length, zero crossings and slope sign changes in nonoverlapping 40-sample windows at 2,048 Hz. Standardize the 1,024 features and fit 200 principal components on the training trials for each fold. Predict five signed forces from the current token and 20 preceding tokens. Each prediction spans 410.16 ms of EMG and advances by 19.53 ms (51.2 Hz). Reset the history at each trial boundary.

| Model | Configuration at 21 tokens | Role |
| --- | --- | --- |
| Linear FIR | Flatten 21 × 200 to 4,200 inputs, five linear outputs, no intercept, relative singular-value cutoff 0.05 | Published baseline |
| Ridge FIR | Same design matrix and output, L2-regularized fit | Test whether regularization accounts for an improvement |
| Causal Mamba | Project 200 → 64, two pre-normalized residual Mamba blocks, state size 16, convolution width 4, expansion 2, final normalization and five-output head | Test input-dependent temporal dynamics |
| Causal Transformer | Project 200 → 64, learned positions, two layers with four heads, 128-wide feedforward layers, dropout 0.1, causal mask, five-output head | Compare attention with the state-space model |

Both neural models read the last token to estimate current force. The cross-user context experiment compared 21, 50 and 100 tokens (0.410, 0.977 and 1.953 s) on identical target timestamps. Validation selected 21 tokens for Mamba and 50 for the Transformer. [Context ablation](context_calibration.md#context-length)

## Experiment B · Cross-subject generalization and calibration

The linear FIR scored **18.65% MVC RMSE** on the three unseen test participants before calibration, **11.00% MVC** with five labeled seconds, and **10.63% MVC** with 25 seconds. [Cross-user FIR protocol and results](cross_user_fir.md)

The session-1 comparison evaluates ridge FIR, Mamba and a causal Transformer on the same 21-token histories and calibration budgets. The head-calibration experiment reduced 25-second Mamba RMSE from 10.09% MVC with affine calibration to 8.84% MVC. [21-token model comparison](cross_user_models.md) · [Head-calibration results](context_calibration.md#held-out-calibration)

Use session 1 for the initial comparison. Keep each participant's trials in one group and fit feature scaling, PCA and each base model on subjects 01–14.

| Participants | Trials | Purpose |
| --- | --- | --- |
| 01–14 | 1–5 | Train the shared base models |
| 15–17 | 1 for calibration, 2–5 for scoring | Select the model settings, regularization and context length |
| 18–20 | 1 for calibration, 2–5 for scoring | Evaluate the fixed protocol on unseen users |

Train the primary cross-subject models to predict force-transducer volts. Zero-shot inference uses EMG and training-set statistics alone. If MVC-normalized errors are also reported, use the independent MVC recordings for scoring and label that evaluation explicitly. Experiment A uses subject- and session-specific MVC to construct its training targets.

Use the same evaluation trials for all three calibration conditions.

1. **Zero-shot.** Use the frozen base model.
2. **Per-finger affine calibration.** Fit five gains and five offsets to paired base predictions and forces. Penalize deviations from unit gain and zero offset. At each 1, 5, 10 and 25 s budget, start again from the base model and use only the corresponding prefix of trial 1. Every model receives the same timestamps. Filter calibration labels within the available prefix and build history within that trial.
3. **Head adaptation.** For Mamba and Transformer, freeze the encoder and refit the final regression head with a penalty toward its pretrained weights. Compare with affine calibration at the same budgets.

Measure calibration time from the start of trial 1 and use windows with a complete history inside the prefix. At the default 21-token context, a 1 s prefix gives 31 labeled predictions. With 100 tokens, the first prediction arrives after 1.95 s, so mark the 1 s condition unavailable. Report the usable window counts with every budget.

Report RMSE and MAE in volts and R² by finger and held-out participant. For each budget, calculate error reduction as `100 × (zero-shot RMSE − calibrated RMSE) / zero-shot RMSE` on the same evaluation trials. Average participants equally. Measure batch-one CPU feature extraction and model latency against the 19.53 ms update interval, with warm-up reported separately.

## Replay and implementation priorities

Start with the published FIR, then use the same split and features for Ridge FIR, Mamba and the Transformer. Implement shared calibration before building the replay app. The app should switch models and calibration profiles while displaying timestamped predictions and measured force on a held-out trial. CSV replay should use the same pipeline. Record which models run on CPU and keep GPU-specific Mamba dependencies optional for replay.

The offline experiments are complete. The replay interface can now use the saved preprocessing, checkpoints, fitted calibration profiles and measured and predicted force traces. Dataset replay uses HySER's offline-filtered signals. A live hardware path requires causal preprocessing and a separate end-to-end latency measurement. [Replay artifacts and timing](context_calibration.md#cpu-inference-and-replay)
