# Predicting fingertip force from forearm EMG

## Interview opening

> How many force measurements do I need from a new wearer before I can predict all five fingertip forces from forearm EMG alone? I started by reproducing the HySER paper. All 100 participant–finger results matched. I held out whole trials from each person and day. A tuned linear model had a root mean squared error of 8.18% of maximum voluntary contraction. A Transformer given the same 410 milliseconds of EMG brought that down to 7.41%.
>
> For a new wearer, I built a streaming decoder using 16 electrodes. It starts with weights learned from other people. Five seconds of calibration gave me only 22 usable force readings for 49 coefficients per head. My original update actually raised average error. I put a floor on the ridge penalty so a short recording had less leverage. That beat the original five-second fit for 18 of 20 wearers on day two. With 25 seconds of fresh calibration, the model reached 11.23% MVC on the wearer’s other trials that day.

Open Overview to introduce the task and the within-person result, then follow Pipeline from Collection through Calibration. Results shows the held-out trace for participant 2, the best-scoring wearer. The Calibration page shows the wearer studies and participant 20’s trial 5 errors. In Replay, compare the forces on that trial before and after fitting on trial 1. Evidence shows how calibration affected each held-out wearer. [Overview](http://127.0.0.1:8050/#overview) · [Pipeline](http://127.0.0.1:8050/#pipeline/acquire) · [Calibration](http://127.0.0.1:8050/#calibration) · [Trial-level scores](../results/directional_calibration/scores.csv)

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

Both models read 21 blocks of 200 PCA features and predict five signed fingertip forces in %MVC.

#### Linear FIR

![Each lag contributes its 200 PCA features multiplied by a learned 200 × 5 weight matrix. Summing across all 21 lags gives five forces.](../scripts/static/linear-fir.svg)

The 21 lag matrices form a single 4,200 × 5 linear map with zero intercept. [Published architecture, Eq. 1](https://doi.org/10.1109/TNSRE.2021.3082551) · [FIR implementation](../scripts/reproduce_random.py)

#### Causal Transformer

![Two pre-normalized encoders apply four-head causal self-attention and a GELU feedforward network with residual connections. A linear head reads the last token and restores each finger’s force scale.](../scripts/static/causal-transformer.svg)

The model projects each 200-component token to width 64 and adds a learned position. Two four-head attention layers can weight the same lag differently as the observed muscle activity changes. A five-output head reads the last token. The mask limits attention to current and earlier tokens. HySER’s zero-phase signal filters use samples on both sides of each time point, so this result measures **offline decoding**. The wearable starts from raw EMG and carries causal filter state across packets. [Transformer implementation](../scripts/sequence_models.py) · [Streaming filters](../scripts/wearable_decoder.py)

### Model training and evaluation

1. **Split by complete trial.** Adjacent histories share 20 of 21 blocks (800 of 840 EMG samples). A random window split could place nearly identical histories in training and test. For each participant and day, train on four Random trials and hold out the fifth. Rotate across trials for 200 test folds.
2. **Fit the original and refined models.** Fit the FIR by least squares, discarding singular values below 5% of the largest to limit noise amplification. Initialize the Transformer afresh in each fold with seed 17. Standardize force targets on the training trials and minimize mean squared error with AdamW for 15 fixed epochs (learning rate 0.001, weight decay 0.01, batch size 128). Use the final checkpoint.
3. **Score identical timestamps.** Trim 100 blocks at each end for filter transients and construct complete histories within the retained segment. Each fold contains 4,240 training histories and 1,060 test timestamps. Compute RMSE by trial and finger, average ten trials per participant–finger cell, then average the 100 cells. The FIR reproduces all 100 published cells at their printed precision. [FIR protocol and results](reproduction.md) · [Neural fold runner](../scripts/within_subject_models.py)

| Model | Mean RMSE (%MVC) | Participants with lower mean RMSE than FIR |
| --- | ---: | ---: |
| Reproduced FIR | 8.5745 | Reference |
| Ridge FIR | 8.1819 | 19/20 |
| Mamba | 9.0993 | 3/20 |
| Causal Transformer | **7.4065** | **20/20** |

With 4,240 overlapping training histories and 4,200 predictors, regularization is a serious alternative explanation for a gain over FIR. The published singular-value cutoff retained a median of 159 directions across folds. In each outer fold, four inner trial splits chose the ridge penalty. The Transformer still beat tuned ridge by **0.7754 MVC points** (paired participant-bootstrap 95% interval **0.55–1.05**) and beat the paper FIR by **1.1680 points** (**0.94–1.43**). Both comparisons favored the Transformer for all 20 participant means. The comparison tests the whole architecture. Isolating attention’s contribution would require a matched model with attention removed. [Paired estimates and per-finger results](reproduction.md#within-subject-neural-comparison) · [Fold ranks](../results/random_fir_folds.csv) · [Nested ridge fit](../scripts/within_subject_ridge.py)

## Experiment B · Cross-subject generalization and calibration

The linear FIR scored **18.65% MVC RMSE** on the three unseen test participants before calibration, **11.00% MVC** with five labeled seconds, and **10.63% MVC** with 25 seconds. [Cross-user FIR protocol and results](cross_user_fir.md)

The session-1 comparison evaluates ridge FIR, Mamba and a causal Transformer on the same 21-token histories and calibration budgets. Mamba projects each token to 64 features and uses two residual state-space blocks (state size 16, convolution width 4, expansion 2) and a final five-output head. In a separate context study, validation compared 21, 50 and 100 tokens at identical target times, selecting 21 for Mamba and 50 for the Transformer. Refitting the Mamba head with 25 seconds of labels reduced RMSE from 10.09% MVC with affine calibration to 8.84% MVC. [21-token comparison](cross_user_models.md) · [Context and calibration results](context_calibration.md)

The initial comparison used session 1. All trials from a participant stayed in one group.

| Participants | Trials | Purpose |
| --- | --- | --- |
| 01–14 | 1–5 | Train the shared base models |
| 15–17 | 1 for calibration, 2–5 for scoring | Select the model settings, regularization and context length |
| 18–20 | 1 for calibration, 2–5 for scoring | Evaluate the fixed protocol on unseen users |

The shared models predicted transducer volts. A new user could start from the frozen model, fit one gain and offset per finger, or refit a neural model’s output head with the encoder frozen. Each calibration fit started from the population model and accessed only its trial-1 prefix. For dense targets, the runner cut the prefix **before** two-sided filtering. At 21 tokens, one second supplied 31 labeled predictions. At 100 tokens, a single history took 1.95 seconds to acquire. The held-out force and independent MVC references entered scoring after prediction. [Contexts, calibration budgets and CPU timings](context_calibration.md)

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
3. **Freeze the profile and score other trials.** Each fitted profile predicts from EMG alone. Independent MVC records convert voltages to %MVC for reporting. Five grouped folds each use 12 people for training, four for selection and four for testing. Each test wearer calibrates on trial 1 of each day and predicts trials 2–5, giving 160 held-out recordings. The interactive example uses the separate reference split of 01–14 for training and 15–17 for model selection, then replays participant 20’s day-one trial 5. [Streaming decoder](../scripts/wearable_decoder.py) · [Split and selection records](../results/directional_calibration/selections.csv)

| Fresh 25 s calibration | Signed RMSE (%MVC) | Directional RMSE (%MVC) | Mean reduction in MVC points (paired 95% interval) | Wearers improved |
| --- | ---: | ---: | ---: | ---: |
| Day 1 | 11.28 | 10.89 | 0.39 (−0.01 to 0.75) | 14/20 |
| Day 2 | 11.97 | **11.23** | **0.74 (0.53 to 0.95)** | **19/20** |

The day-two reduction is **6.2% relative** to the signed calibration baseline. With the same 125 readings, spreading them across 25 seconds also beat concentrating them in the first five seconds for every wearer on day two in the signed-model duration control. The intervals resample participants and are conditional on the fitted folds. Some day-one participants contributed to exploratory development. Day two supplied an independent recording session. [Paired directional results](../results/directional_calibration/paired.csv) · [Equal-reading duration control](../results/sparse_calibration/schedule.csv) · [Ablations and evaluation details](directional_calibration.md)

**What happens with only five seconds?** A head has 48 feature weights and an intercept. With 22 usable readings, its design matrix has rank at most 22. The original fit scaled the total ridge penalty by the number of observations. The revised fit gives that penalty a floor equal to its value at 122 pairs. Five-second day-two RMSE fell from 14.65 to **13.94% MVC**. Day one fell from 13.39 to 12.81%, while the frozen population model scored 12.48%. Both rules coincide at 122 pairs. This follow-up used the original cohort after observing the short-fit failure. [Paired comparisons and uncertainty](directional_calibration.md#five-second-calibration) · [Solver](../scripts/sparse_calibration.py)

**What does the latency measure?** After startup or a packet gap, the decoder needs 840 new samples (410.16 ms) to produce its first estimate. It then advances every 40 samples (19.53 ms). Filtering one such packet, computing features and predicting all five forces took 0.035 ms at p95 on an Apple M5 Pro with recorded data in memory. The exported directional profile is 7.1 KiB. Acquisition, transport and end-to-end delay on a physical band require a device test. [Measured CPU timings](../results/directional_calibration/latency.csv) · [Streaming API](wearable.md) · [Calibration and inference commands](../README.md#fit-a-personal-model)
