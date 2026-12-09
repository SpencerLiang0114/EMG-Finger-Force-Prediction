# Cross-user model comparison

The Transformer had the lowest mean error without calibration. FIR led after 5 and 10 labeled seconds. At 25 seconds, Mamba reached **10.09% MVC**, 0.54 percentage points below FIR (5.1% relative). Its three training seeds scored **9.37–10.46% MVC** at that budget. These results cover 12 trials from three held-out people. [Per-trial scores](../results/cross_user_models.csv)

## Held-out force error

![Test RMSE across the five calibration budgets for FIR, ridge FIR, Mamba and Transformer](../results/cross_user_model_rmse.png)

Shading spans the lowest and highest seed-level mean for each neural model. Each plotted point uses all three test participants.

Each cell averages one RMSE per trial and finger, weighting all participants equally. Neural entries also average the three independent fits. The bold entries have the lowest mean error at each budget.

| RMSE (%MVC) | No calibration | 1 s | 5 s | 10 s | 25 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIR | 18.65 | **12.42** | **11.00** | **10.75** | 10.63 |
| Ridge FIR | 13.03 | 12.77 | 12.12 | 11.92 | 11.68 |
| Mamba | 13.82 | 13.68 | 13.30 | 11.51 | **10.09** |
| Transformer | **12.81** | 12.76 | 12.49 | 11.68 | 10.45 |

| RMSE (V) | No calibration | 1 s | 5 s | 10 s | 25 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIR | 0.06643 | 0.06254 | **0.05413** | **0.05257** | 0.04978 |
| Ridge FIR | 0.06227 | 0.06185 | 0.06072 | 0.05985 | 0.05832 |
| Mamba | 0.06637 | 0.06619 | 0.06537 | 0.05459 | **0.04746** |
| Transformer | **0.06074** | **0.06062** | 0.05988 | 0.05572 | 0.05031 |

Mamba’s 25 s improvement over FIR came from participants 18 and 20. Their errors fell from 14.00 to 12.87 and from 9.52 to 8.32% MVC, respectively. Participant 19 favored FIR, at 8.37 versus 9.08% MVC. Mamba also had the lowest mean voltage MAE at 25 s (0.03323 V). FIR had the highest mean voltage R² (0.175 versus −0.002 for Mamba). Each R² measures error relative to that trial and finger’s own force variance.

## CPU latency

On an Apple M5 Pro, Mamba took **1.09 ms** at the 95th percentile for one five-finger prediction. The Transformer took **0.15 ms**. The EMG window advances every 19.53 ms.

| Operation | First timed call (ms) | Warm median (ms) | Warm 95th percentile (ms) |
| --- | ---: | ---: | ---: |
| EMG features and PCA for one 40-sample window | 0.1210 | 0.0467 | 0.0584 |
| FIR prediction | 0.0224 | 0.0179 | 0.0206 |
| Ridge FIR prediction | 0.0085 | 0.0045 | 0.0048 |
| Mamba prediction | 1.8418 | 0.8708 | 1.0935 |
| Transformer prediction | 0.5717 | 0.1350 | 0.1490 |

Timing used participant 01’s preprocessed EMG in memory. The feature measurement starts with a single 40-sample block. Each predictor starts with a prepared 21-token history and returns five voltages. Each operation had 20 warm-up calls followed by 200 timed calls. Both neural models used their seed-17 weights and one PyTorch CPU thread.

## Protocol

All four models use the session-1 Random trials. Participants 01–14 supply the training data for feature scaling, 200-component PCA and force prediction. Each input contains 21 consecutive EMG windows (410 ms), ordered from oldest to current and drawn from one trial. Each model predicts five simultaneous transducer voltages. [Shared features and targets](../scripts/reproduce_random.py) · [Comparison runner](../scripts/compare_models.py)

| Model | Base parameters | Fit |
| --- | ---: | --- |
| FIR | 21,000 | Least squares with the published relative singular-value cutoff of 0.05 and no intercept. |
| Ridge FIR | 21,000 | Same inputs and no intercept. Minimize mean squared residuals plus an L2 penalty. Select α from 0.1, 1, 10, 100 and 1,000 using zero-shot voltage RMSE. |
| Mamba | 78,725 | Project 200 components to width 64. Use two residual Mamba-1 blocks with state size 16, convolution width 4 and expansion 2. Apply LayerNorm and a five-output linear head to the last token. |
| Transformer | 81,605 | Same input projection and output head. Add learned positions and use two pre-normalized, causally masked layers with four heads, feedforward width 128, GELU and dropout 0.1. |

Both neural models train from scratch with AdamW, learning rate 0.001, weight decay 0.01, gradient norm limit 1 and batch size 128. Targets are standardized using per-finger training statistics and converted back to volts for evaluation. Each epoch samples every fifth target in every training trial and rotates the starting offset. Over 15 epochs, each of the 74,200 training targets is visited three times. Each architecture uses the same three seeds (17, 29 and 43) and example order for a given seed. The Mamba implementation runs in PyTorch on CPU and Apple Metal. [Neural regressors](../scripts/sequence_models.py) · [Mamba implementation](https://pypi.org/project/mambapy/1.2.0/) · [Mamba paper](https://arxiv.org/abs/2312.00752)

Participants 15–17 select the neural checkpoint for each seed and the ridge coefficient by zero-shot RMSE in volts, averaging the trial–finger errors equally. For each fitted model, those same validation participants select a per-finger affine calibration penalty from 1, 10, 100 and 1,000. The penalty minimizes mean voltage RMSE across the four nonzero budgets. Each budget uses only the available prefix of trial 1, with labels filtered inside that prefix. [Calibration protocol](cross_user_fir.md#protocol)

Validation selected ridge α = 1,000, the strongest penalty tested. In seed order (17, 29, 43), Mamba selected epochs 7, 4 and 5, and the Transformer selected epochs 2, 1 and 3. The affine penalties were 10 for FIR, 1,000 for ridge, (1,000, 100, 1,000) for Mamba and 1,000 for every Transformer seed.

Participants 18–20 supply the held-out test. Every calibration condition scores trials 2–5 at the same 1,060 timestamps per trial. The 1, 5, 10 and 25 s prefixes supply 31, 236, 492 and 1,260 labeled predictions per participant. Voltage scores use the recorded transducer targets. Percentage-of-MVC scores use each test participant’s independent finger- and direction-specific MVC measurements. The CSV records per-trial and per-finger RMSE, MAE and R² in both units. [Trial and finger scores](../results/cross_user_models.csv)

## Reproduce

Run from the repository root. The default command fits all four models. The second model run repeats seed 17 and measures CPU latency.

```sh
bash scripts/download_hyser.sh --paper
uv run --python 3.12 scripts/compare_models.py
uv run --python 3.12 scripts/compare_models.py --seeds 17 --cpu-latency
```

The runner automatically uses CUDA, Metal or CPU for the neural models, in that order. The reported training runs used Metal. Use `--models mamba` to run Mamba alone, `--device cpu` to select CPU or `--output PATH` to choose the CSV location. The seed-17 repeat reproduced all 2,400 rows for that seed and the two linear models exactly. Across the 600 FIR rows, all six error metrics matched the original benchmark within an absolute tolerance of 10⁻¹¹. [Original FIR scores](../results/cross_user_fir.csv)
