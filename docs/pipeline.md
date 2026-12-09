# Predicting fingertip force from forearm EMG

On the HySER Random task, Jiang et al. reported **8.57% MVC** mean root mean squared error (RMSE). The FIR reproduction scored **8.5745% MVC** and the causal Transformer scored **7.4065% MVC** on the same 200 test trials. The reduction was **1.1680 MVC points (13.62% relative)**. All 20 participants improved on average. Resampling the 20 paired participant means gave a 95% bootstrap interval of **0.94–1.43 points** for the reduction. [Jiang et al., Table VII](https://doi.org/10.1109/TNSRE.2021.3082551) · [Per-trial FIR scores](../results/random_fir_folds.csv) · [Per-trial neural scores](../results/within_subject_models.csv)

On participant 18’s day-one trial 2, thumb RMSE fell from 7.30 to 6.23% MVC, while little-finger error rose from 11.58 to 13.21% MVC. The replay shows the measured and predicted forces for each finger on this recording. [Open the benchmark trace](http://127.0.0.1:8050/#present/results) · [Trace export](../scripts/export_benchmark_replay.py)

## Data collection

HySER researchers recorded 20 participants twice, on separate days. During the Random task, each person made freely chosen combinations of isometric finger flexion and extension in five 25-second trials per visit. The fingertips rested in fixed supports, and the participant saw the forces on a screen. This setup let the team measure force while the fingers stayed in place. [HySER v2.0.0](https://physionet.org/content/hd-semg/2.0.0/) · [Jiang et al., Fig. 1 and §II](https://doi.org/10.1109/TNSRE.2021.3082551)

Four 8 × 8 electrode arrays covered distal and proximal flexor and extensor regions of the forearm. They recorded 256 channels of surface electromyography (EMG) at 2,048 Hz. Five independent transducers recorded signed fingertip force at 100 Hz. Separate maximum voluntary contraction (MVC) trials established a reference for each finger in each direction, person and session. [HySER acquisition protocol](https://physionet.org/content/hd-semg/2.0.0/) · [Authors’ MVC implementation](https://github.com/Open-EXG/Toolbox-Hyser/blob/ec26459026bef12246dfb1658d05298ee5442457/function/get_mvc.m)

## Synchronization and target construction

A hardware trigger marked task onset in both acquisition systems. The WFDB headers give the sample rates and voltage gains. Two software alignment rules serve different supervision budgets. [Jiang et al., §II](https://doi.org/10.1109/TNSRE.2021.3082551) · [WFDB input adapter](../scripts/recording_io.py)

| Target | Construction | Reason |
| --- | --- | --- |
| Dense benchmark target | Divide each signed force by the matching flexion or extension MVC and express it as a percentage. Apply an eighth-order zero-phase 10 Hz low-pass filter, resample to the 2,048 Hz EMG clock and average each successive 40 samples. | One five-finger target covers the same 19.53 ms as its EMG feature block. Sign and finger-specific strength are preserved. |
| Sparse personal calibration target | Take every twentieth raw 100 Hz force reading for the 5 Hz schedule. Convert its time to an integer EMG sample index and use the latest complete history ending at or before that index, less than 40 samples earlier. | Each pair uses an observed force vector and EMG already available at that time. The fit uses only the scheduled readings. |

For example, the trial-1 reading at 0.60 s maps to EMG sample 1,228. The last complete window ends at sample 1,200, 28 samples earlier. The earlier three readings precede the first 840-sample history. [Dense label filter and resampler](../scripts/force_signal.py) · [Sparse matching rule](../scripts/sparse_calibration.py) · [Recorded readings](../results/sparse_calibration/subject18_s1_t1_5hz.csv)

## Preprocessing and feature extraction

The paper and Transformer comparison use the released, offline-filtered EMG. The HySER team applied zero-phase 10 Hz high-pass and 500 Hz low-pass filters, followed by notches at 50 Hz and its harmonics through 400 Hz. Per 40-sample block, root mean square measures amplitude, waveform length measures total variation, and zero crossings and slope sign changes count oscillations above a 0.4 mV difference threshold. That yields 256 channels × 4 features = 1,024 values. [Jiang et al., §III](https://doi.org/10.1109/TNSRE.2021.3082551) · [Authors’ Random-task script](https://github.com/Open-EXG/Toolbox-Hyser/blob/ec26459026bef12246dfb1658d05298ee5442457/main_random.m)

Each training fold supplies its own feature means, standard deviations and 200 principal components. Reusing those parameters on the test trial keeps the test recording out of feature selection. Stack the current block and 20 earlier blocks **within one trial** so activity preceding a force change can contribute to its prediction. PCA reduces this history from 21,504 raw feature values to 4,200 predictors. Each prediction sees 410.16 ms of EMG and advances by 19.53 ms. The Transformer’s causal mask operates on these tokens. The streaming wearable described below applies causal filters directly to raw EMG. [Feature, PCA and target implementation](../scripts/reproduce_random.py)

## Experiment A · Within-subject benchmark

### Model architectures

```mermaid
flowchart TB
    H["21 EMG blocks × 200 PCA features"]
    subgraph FIR["Jiang et al. · Finite impulse response model"]
        direction TB
        F1["Flatten to 4,200 component–lag values"] --> F2["Linear map from 4,200 to 5 with zero intercept"]
        F2 --> F3["Five signed finger forces in %MVC"]
    end
    subgraph TR["Refinement · Causal Transformer"]
        direction TB
        T1["Project each token from 200 to 64 and add learned positions"]
        subgraph BLOCK["Encoder block × 2"]
            T2["LayerNorm → 4-head masked attention → residual add"]
            T2 --> T3["LayerNorm → 128-wide GELU feedforward → 64 features → residual add"]
        end
        T1 --> T2
        T3 --> T4["Last token → LayerNorm → linear 64 → 5 → restore %MVC scale"]
    end
    H --> F1
    H --> T1
```

The FIR learns a fixed weight for each lag and component in each finger’s output. The Transformer retains token order and can vary the attention paid to earlier activity with each input history. Both see the same recorded inputs and predict the same five signed forces. Each Transformer block uses residual connections and dropout 0.1. [Published architecture, Eq. 1](https://doi.org/10.1109/TNSRE.2021.3082551) · [Implemented Transformer](../scripts/sequence_models.py)

### Model training and evaluation

1. **Split by complete trial.** For each participant and day, train on four Random trials and hold out the fifth. Rotate all five choices. The 20 participants and two days produce 200 test folds. Keeping overlapping histories in one trial prevents shared raw samples across training and testing.
2. **Fit the original and refined models.** Fit the FIR by least squares, discarding singular values below 5% of the largest to limit noise amplification. Initialize the Transformer afresh in each fold. Standardize force targets on the training trials and minimize mean squared error with AdamW for 15 fixed epochs (learning rate 0.001, weight decay 0.01, batch size 128). Use the final checkpoint.
3. **Score identical timestamps.** Trim 100 blocks at each end for filter transients and construct complete histories within the retained segment. Each fold contains 4,240 training histories and 1,060 test timestamps. Compute RMSE by trial and finger, average ten trials per participant–finger cell, then average the 100 cells. The FIR reproduces all 100 published cells at their printed precision. [FIR protocol and results](reproduction.md) · [Neural fold runner](../scripts/within_subject_models.py)

| Model | Mean RMSE (%MVC) | Participants with lower mean RMSE than FIR |
| --- | ---: | ---: |
| Reproduced FIR | 8.5745 | Reference |
| Ridge FIR | 8.1819 | 19/20 |
| Mamba | 9.0993 | 3/20 |
| Causal Transformer | **7.4065** | **20/20** |

Ridge FIR tests how far linear regularization alone takes the benchmark. The Transformer improved on ridge by another 0.7754 MVC points and lowered mean error for all 20 participants in that comparison. [Paired estimates and per-finger results](reproduction.md#within-subject-neural-comparison)

## Experiment B · Cross-subject generalization and calibration

The linear FIR scored **18.65% MVC RMSE** on the three unseen test participants before calibration, **11.00% MVC** with five labeled seconds, and **10.63% MVC** with 25 seconds. [Cross-user FIR protocol and results](cross_user_fir.md)

The session-1 comparison evaluates ridge FIR, Mamba and a causal Transformer on the same 21-token histories and calibration budgets. Mamba projects each token to 64 features and uses two residual state-space blocks (state size 16, convolution width 4, expansion 2) and a final five-output head. In a separate context study, validation compared 21, 50 and 100 tokens at identical target times, selecting 21 for Mamba and 50 for the Transformer. Refitting the Mamba head with 25 seconds of labels reduced RMSE from 10.09% MVC with affine calibration to 8.84% MVC. [21-token comparison](cross_user_models.md) · [Context and calibration results](context_calibration.md)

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

## Wearer calibration and inference

The paper learns a personal FIR from four fully labeled trials by the same participant on the same day. MVC recordings set the target scale. The wearable experiment asks a different practical question. Given a population decoder and **one short recording** from a new wearer, how accurately can that person’s subsequent forces be predicted? Its matched comparison holds electrode count, calibration readings and scoring trials fixed across the signed and directional fits.

```mermaid
flowchart TB
    R["16 named raw electrodes at 2,048 Hz"] --> X["Causal 20–450 Hz bandpass and 50 Hz harmonic notches"]
    X --> B["RMS per 40 samples → means over trailing groups of 12, 6 and 3 blocks"]
    B --> F["48 features scaled using day-one training participants"]
    F --> S["Signed baseline with 5 ridge outputs"]
    F --> D["Directional refinement with 5 flexion + 5 extension outputs"]
    D --> P["Rectify each head, then subtract flexion from extension"]
    S --> Y["Five signed transducer voltages at 51.2 Hz"]
    P --> Y
```

1. **Train the population models.** Select four electrodes from each forearm grid to reduce raw bandwidth sixteenfold. Carry filter state across packets and reset after a gap. The three trailing RMS averages preserve recent and earlier activity within 410 ms. Fit population ridge weights and feature scales on day-one training participants. Select regularization on separate validation participants by mean voltage RMSE after 25 seconds of calibration.
2. **Fit the new wearer.** Keep the population scales fixed. Pair trial-1 EMG with 125 five-finger readings at 5 Hz over 25 seconds, yielding 122 usable observations after warm-up. Ridge regression fits corrections to the population weights and intercepts. One signed head per finger is the project baseline. The refinement splits each measured voltage into flexion and extension magnitudes, clips each predicted magnitude at zero and subtracts flexion from extension. Weights from the opposite muscle group receive four times the ridge penalty. Both heads still use all electrodes. [Calibration fit](../scripts/sparse_calibration.py) · [Population heads and penalties](../scripts/evaluate_directional_calibration.py)
3. **Freeze the profile and score other trials.** Each fitted profile predicts from EMG alone. Independent MVC records convert voltages to %MVC for reporting. Five grouped folds each use 12 people for training, four for selection and four for testing. Each test wearer calibrates on trial 1 of each day and predicts trials 2–5, giving 160 held-out recordings. The interactive example uses the separate reference split of 01–14 for training, 15–17 for model selection and participant 18 for replay. [Streaming decoder](../scripts/wearable_decoder.py) · [Split and selection records](../results/directional_calibration/selections.csv)

| Fresh 25 s calibration | Signed RMSE (%MVC) | Directional RMSE (%MVC) | Mean reduction in MVC points (paired 95% interval) | Wearers improved |
| --- | ---: | ---: | ---: | ---: |
| Day 1 | 11.28 | 10.89 | 0.39 (−0.01 to 0.75) | 14/20 |
| Day 2 | 11.97 | **11.23** | **0.74 (0.53 to 0.95)** | **19/20** |

The day-two reduction is **6.2% relative** to the signed calibration baseline. With the same 125 readings, spreading them across 25 seconds also beat concentrating them in the first five seconds for every wearer on day two in the signed-model duration control. The intervals resample participants and are conditional on the fitted folds. Some day-one participants contributed to exploratory development. Day two supplied an independent recording session. [Paired directional results](../results/directional_calibration/paired.csv) · [Equal-reading duration control](../results/sparse_calibration/schedule.csv) · [Ablations and evaluation details](directional_calibration.md)

The portable calibration model stores population weights, feature scales and selected penalties. Fitting exports a standalone profile with electrode order, scales and personal coefficients, 5.2 KiB for the signed decoder or 7.1 KiB for the directional decoder. Each stream keeps its own filter and window state. CPU timings cover recorded data in memory. [Streaming API and timing](wearable.md) · [Calibration and inference commands](../README.md#fit-a-personal-model)
