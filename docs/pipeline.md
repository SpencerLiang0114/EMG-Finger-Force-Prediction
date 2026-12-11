# Predicting fingertip force from forearm EMG

The featured model averages a causal Transformer and directional ridge to predict five signed finger forces from 256 forearm electrodes. With pretraining on the other 19 wearers and fine-tuning on four same-day trials, it scored **6.3577% MVC RMSE** on the fifth. Separate studies evaluate sparse calibration with 256 electrodes and streaming replay with 16. [Run the app](../README.md#run-locally) · [Within-person scores](within_subject_mixers.md) · [Wearable calibration](directional_calibration.md#web-replay)

## Data collection

HySER researchers recorded 20 participants twice, on separate days. During the Random task, each person made freely chosen combinations of isometric finger flexion and extension in five 25-second trials per visit. The fingertips rested in fixed supports, and the participant saw the forces on a screen. This setup let the team measure force while the fingers stayed in place. [HySER v2.0.0](https://physionet.org/content/hd-semg/2.0.0/) · [Jiang et al., Fig. 1 and §II](https://doi.org/10.1109/TNSRE.2021.3082551)

Four 8 × 8 electrode arrays covered distal and proximal flexor and extensor regions of the forearm. They recorded 256 channels of surface electromyography (EMG) at 2,048 Hz. Five independent transducers recorded signed fingertip force at 100 Hz. Separate maximum voluntary contraction (MVC) trials established a reference for each finger in each direction, person and session. [HySER acquisition protocol](https://physionet.org/content/hd-semg/2.0.0/) · [Authors’ MVC implementation](https://github.com/Open-EXG/Toolbox-Hyser/blob/ec26459026bef12246dfb1658d05298ee5442457/function/get_mvc.m)

## Synchronization and target construction

A hardware trigger marked task onset in both acquisition systems. The WFDB headers give the sample rates and voltage gains. Two software alignment rules serve different supervision budgets. [Jiang et al., §II](https://doi.org/10.1109/TNSRE.2021.3082551) · [WFDB input adapter](../scripts/recording_io.py)

| Target | Construction | Reason |
| --- | --- | --- |
| Dense benchmark target | Divide each signed force by the matching flexion or extension MVC and express it as a percentage. Apply an eighth-order zero-phase 10 Hz low-pass filter. Upsample force from 100 Hz to the 2,048 Hz EMG grid using polyphase resampling, then average force within each 40-sample EMG block. | One five-finger target covers the same 19.53 ms as its EMG feature block. Sign and finger-specific strength are preserved. |
| Sparse personal calibration target | Take every twentieth raw 100 Hz force reading for the 5 Hz schedule. Convert its time to an integer EMG sample index and use the latest complete history ending at or before that index, less than 40 samples earlier. | Each pair uses an observed force vector and EMG already available at that time. The fit uses only the scheduled readings. |

For example, the trial-1 reading at 0.60 s maps to EMG sample 1,228. The last complete window ends at sample 1,200, 28 samples earlier. The earlier three readings precede the first 840-sample history. [Dense label filter and resampler](../scripts/force_signal.py) · [Sparse matching rule](../scripts/sparse_calibration.py) · [Recorded readings](../results/sparse_calibration/subject18_s1_t1_5hz.csv)

## Preprocessing and feature extraction

The paper and Transformer comparison use the released, offline-filtered EMG. The HySER team applied zero-phase 10 Hz high-pass and 500 Hz low-pass filters, followed by notches at 50 Hz and its harmonics through 400 Hz. Per 40-sample block, root mean square measures amplitude, waveform length measures total variation, and zero crossings and slope sign changes count oscillations above a 0.4 mV difference threshold. That yields 256 channels × 4 features = 1,024 values. [Jiang et al., §III](https://doi.org/10.1109/TNSRE.2021.3082551) · [Authors’ Random-task script](https://github.com/Open-EXG/Toolbox-Hyser/blob/ec26459026bef12246dfb1658d05298ee5442457/main_random.m)

Each training fold supplies its own feature means, standard deviations and 200 principal components. Reusing those parameters on the test trial keeps the test recording out of feature selection. Stack the current block and 20 earlier blocks **within one trial** so activity preceding a force change can contribute to its prediction. PCA reduces this history from 21,504 raw feature values to 4,200 predictors. Each prediction sees 410.16 ms of EMG and advances by 19.53 ms. The Transformer’s causal mask operates on these tokens. The streaming wearable described below applies causal filters directly to raw EMG. [Feature, PCA and target implementation](../scripts/reproduce_random.py)

## Experiment A · Within-subject benchmark

### Model architectures

The two branches read the same 410 ms EMG history. Each produces five signed estimates in % MVC. For every finger and timestamp, the final force is **(Transformer + directional ridge) / 2**.

#### Directional ridge

![Three electrode RMS bands feed ten directional ridge heads. After clipping both magnitudes at zero, extension minus flexion gives each finger’s signed force.](../scripts/static/directional-ridge.svg)

Pool the 21 RMS blocks into the oldest 12, middle 6 and newest 3, retaining the physical electrode order. Standardize the resulting 768 features using the training trials. Fit a linear head with an intercept for each finger and direction. Flexor-site coefficients incur four times the usual squared-weight penalty in the extension heads, and extensor sites incur the corresponding penalty in the flexion heads. Clip both outputs at zero and subtract flexion from extension. [Fit and prediction code](../scripts/within_subject_mixers.py)

#### Causal Transformer

![Two pre-normalized encoders apply four-head causal self-attention and a GELU feedforward network with residual connections. A linear head reads the last token and restores each finger’s force scale.](../scripts/static/causal-transformer.svg)

The model projects each 200-component token to width 64 and adds a learned position. Two four-head attention layers can weight the same lag differently as the observed muscle activity changes. A five-output head reads the last token. The mask limits attention to current and earlier tokens. HySER’s zero-phase signal filters use samples on both sides of each time point, so this result measures **offline decoding**. The wearable starts from raw EMG and carries causal filter state across packets. [Transformer implementation](../scripts/sequence_models.py) · [Streaming filters](../scripts/wearable_decoder.py)

### Model training and evaluation

1. **Split by complete trial.** Adjacent histories share 20 of 21 blocks (800 of 840 EMG samples). A random window split could place nearly identical histories in training and test. For each participant and day, train on four Random trials and hold out the fifth. Rotate across trials for 200 test folds.
2. **Fit the branches.** Within the four training trials, hold out each trial once to choose the ridge penalty by mean trial–finger RMSE, then refit on all four. Fit the Transformer’s PCA and target scaling on the 19 source wearers. At seed 17, pretrain on every source window once, then fine-tune on the four personal trials, visiting each window three times. The branch weights in the final average are fixed at ½.
3. **Score identical timestamps.** Trim 100 blocks from both ends and construct complete histories within the retained segment. Each fold has 4,240 training histories and 1,060 test timestamps. Compute RMSE per trial and finger, then average over the 1,000 scores. [Benchmark and reproduction](within_subject_mixers.md)

| Model | Mean RMSE (% MVC) |
| --- | ---: |
| **Pretrained + fine-tuned Transformer with directional ridge** | **6.3577** |
| One learned weight | 6.3702 |
| One learned weight per finger | 6.3836 |
| Personal-only Transformer with directional ridge | 6.6184 |
| Directional ridge | 6.8569 |
| Pretrained and fine-tuned Transformer | 6.9528 |
| Personal-only Transformer | 7.4065 |
| Direct ridge FIR | 8.1819 |
| Reproduced FIR | 8.5745 |

The pretrained blend reduced error by 0.2606 MVC points versus the personal-only directional blend (paired 95% participant-bootstrap interval 0.1930–0.3307). All 20 participants improved. [Training schedules](training_strategies.md) · [Trial and finger scores](../results/directional_transfer/within_scores.csv)

## Sparse calibration of the 256-electrode blend

For first-time wearers, train the two branches on 12 other wearers. For returning wearers, also fine-tune the Transformer and fit directional ridge on the wearer’s five day-one trials. On the evaluation day, use 22 or 122 sparse trial-1 EMG–force pairs to fit the output correction in volts. Freeze that fit before predicting trials 2–5. Four separate validation wearers select settings. The validation-selected 25-second method reached 10.14% MVC on first-time day one, 10.44 on first-time day two and 9.94 on returning day two. [Protocol, controls and uncertainty](dense_calibration.md)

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
    F --> D["Directional decoder with 5 flexion + 5 extension outputs"]
    T["Trial 1 paired EMG and fingertip forces"] --> G["Estimate a gain per finger and short-fit offsets"]
    G --> D
    T --> U["With enough pairs, update weights for observed flexion and extension"]
    U --> D
    D --> P["Rectify each head, then subtract flexion from extension"]
    S --> Y["Five signed transducer voltages at 51.2 Hz"]
    P --> Y
```

1. **Train the population models.** Select four electrodes from each forearm grid to reduce raw bandwidth sixteenfold. Carry filter state across packets and reset after a gap. The three trailing RMS averages preserve recent and earlier activity within 410 ms. Fit population ridge weights and feature scales on day-one training participants. Select regularization on separate validation participants by mean voltage RMSE after 25 seconds of calibration.
2. **Fit the new wearer on trial 1.** At 5 Hz, the first 5 seconds give 22 usable pairs after warm-up. The replay estimates a gain per finger, stabilized by a gain shared across the hand, and small flexion and extension offsets. In 25 seconds, 122 pairs are available. Each direction gets more of its personal ridge weights when the readings repeatedly show appreciable force in that direction. A rarely observed direction retains more of its population response. [Replay fit](../scripts/replay_model.py) · [Update rule](directional_calibration.md#web-replay)
3. **Freeze the profile and score other trials.** Each fitted profile predicts from EMG alone. Independent MVC records convert voltages to % MVC for scoring. The interactive recording comes from participant 20, trial 5 on day one or two. Its reference model trained on participants 01–14, with settings checked on 15–17. The grouped evaluation scores 160 recordings from trials 2–5 using fresh same-day calibration. The replay’s 25-second update lowers mean RMSE on 143 of them. [Streaming decoder](../scripts/wearable_decoder.py) · [Replay scores](../results/directional_calibration/replay_scores.csv)

| Original 25 s calibration study | Signed RMSE (%MVC) | Directional RMSE (%MVC) | Mean reduction in MVC points (paired 95% interval) | Wearers improved |
| --- | ---: | ---: | ---: | ---: |
| Day 1 | 11.28 | 10.89 | 0.39 (−0.01 to 0.75) | 14/20 |
| Day 2 | 11.97 | **11.23** | **0.74 (0.53 to 0.95)** | **19/20** |

The day-two reduction is **6.2% relative** to the signed calibration baseline. With the same 125 readings, spreading them across 25 seconds also beat concentrating them in the first five seconds for every wearer on day two in the signed-model duration control. The intervals resample participants and are conditional on the fitted folds. Some day-one participants contributed to exploratory development. Day two supplied an independent recording session. [Paired directional results](../results/directional_calibration/paired.csv) · [Equal-reading duration control](../results/sparse_calibration/schedule.csv) · [Ablations and evaluation details](directional_calibration.md)

**What happens with only five seconds?** A directional head has 48 feature weights and an intercept, but the recording provides only 22 pairs. An earlier study increased the ridge penalty for short recordings. Its mean RMSE was 12.81% MVC on day one and 13.94% MVC on day two. The replay’s gain-and-offset fit scores 12.27 and 14.27 on the same days, compared with 12.48 and 14.54 before calibration. [Original penalty study](directional_calibration.md#five-second-calibration) · [Replay comparison by day](directional_calibration.md#replay-fit-across-20-wearers)

**What does the latency measure?** After startup or a packet gap, the decoder needs 840 new samples (410.16 ms) to produce its first estimate. It then advances every 40 samples (19.53 ms). Filtering one such packet, computing features and predicting all five forces took 0.035 ms at p95 on an Apple M5 Pro with recorded data in memory. The exported directional profile is 7.1 KiB. Acquisition, transport and end-to-end delay on a physical band require a device test. [Measured CPU timings](../results/directional_calibration/latency.csv) · [Streaming API](wearable.md) · [Calibration and inference commands](directional_calibration.md#fit-a-personal-model)
