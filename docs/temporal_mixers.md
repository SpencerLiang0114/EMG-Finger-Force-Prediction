# Predicting five-finger force in new wearers with multiscale convolution and state-space models

**The causal Transformer blended equally with directional ridge had the lowest five-finger RMSE after a fresh 25-second calibration on day two (10.99% MVC).** Of the new candidates, the standard Mamba-2 and ridge blend came closest (11.26% MVC). Seventeen of 20 participants had lower error with the Transformer blend. Every model kept pace with the 19.53 ms update interval on the desktop CPU used for timing.

## Force prediction error across two days

The table reports RMSE as a percentage of maximum voluntary contraction (% MVC). Trials and fingers have equal weight, and lower values indicate better predictions. The 0, 5 and 25 s columns give the duration of personal force measurements collected on the test day. The final column uses the wearer's day-one 25 s profile on day two.

| Decoder | Day 1, 0 s | 5 s | 25 s | Day 2, 0 s | 5 s | 25 s | Day 1 profile on day 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Directional ridge | 12.48 | 12.81 | 10.89 | 14.54 | 13.94 | 11.23 | 14.53 |
| Transformer | 13.05 | 14.38 | 11.33 | 15.95 | 15.58 | 12.02 | 15.91 |
| Multiscale causal convolution | 14.12 | 15.21 | 12.43 | 15.81 | 16.03 | 12.76 | 16.05 |
| Standard Mamba-2 | 13.44 | 14.79 | 11.90 | 16.02 | 15.86 | 12.91 | 16.13 |
| Compact selective SSD | 14.10 | 15.19 | 12.31 | 16.62 | 16.77 | 13.11 | 16.77 |
| Compact Mamba-3-style SSM | 14.28 | 15.11 | 12.34 | 16.63 | 16.59 | 13.03 | 16.64 |
| Transformer + ridge | **11.74** | **12.50** | **10.52** | 13.95 | **13.50** | **10.99** | **14.07** |
| Multiscale causal convolution + ridge | 12.28 | 12.90 | 11.03 | 14.14 | 13.69 | 11.35 | 14.22 |
| Standard Mamba-2 + ridge | 11.86 | 12.68 | 10.70 | **13.94** | 13.57 | 11.26 | 14.09 |
| Compact selective SSD + ridge | 12.25 | 12.87 | 10.89 | 14.26 | 13.96 | 11.39 | 14.30 |
| Compact Mamba-3-style SSM + ridge | 12.31 | 12.82 | 10.91 | 14.30 | 13.98 | 11.37 | 14.34 |

- **Standard Mamba-2 and Transformer.** After 25 s of same-day calibration, Mamba-2 alone had 0.58 MVC percentage points more error than the Transformer on day one (paired 95% interval 0.36 to 0.79) and 0.89 points more on day two (0.67 to 1.12). Blending each model equally with ridge narrowed those gaps to 0.18 points (0.04 to 0.31) and 0.28 points (0.16 to 0.41). The two Mamba-2 blends scored 11.26 and 11.27 on day two, compared with 10.96 and 11.01 for the corresponding Transformer seeds. With zero calibration on day two, the blends differed by just 0.006 points and the paired interval crossed zero.
- **Rotating states.** Adding rotating states and a trapezoidal update to the compact SSD reduced day-two error from 13.11 to 13.03 after 25 s of calibration. The paired difference was −0.08 points (−0.28 to +0.08), with improvement in 9 of 20 wearers. On day one, error was 0.03 points higher (−0.20 to +0.26). The benefit at this window length varied by day.
- **Recalibration.** Collecting 25 s of fresh labels on day two lowered the Transformer blend's RMSE from 14.07 with the old profile to 10.99, and the Mamba-2 blend's from 14.09 to 11.26. Both reductions (3.08 and 2.83 points) exceeded the gap between blends under matched calibration. With fresh day-two calibration, the Transformer blend had a mean absolute error (MAE) of 8.05% MVC and a voltage RMSE of 59.36 mV. The Mamba-2 blend scored 8.25% MVC and 60.51 mV. [Results by condition and seed](../results/temporal_mixers/summary.csv) · [Paired differences and intervals by wearer](../results/temporal_mixers/paired.csv)

![Paired RMSE differences from the matched Transformer and 95% intervals on each recording day. For all new models, the intervals lie above zero after 25 s of same-day calibration.](../results/temporal_mixers/paired.png)

## Real-time computation

On an Apple M5 Pro CPU, we ran 20 warm-up updates and timed 1,240 individual packets from the same raw recording. The table gives the 95th-percentile processing time, including filtering, feature extraction and force prediction. Multiscale convolution was the fastest neural model. Directional ridge took 0.040 ms and had lower mean error after day-two calibration than each of the four new blends. [Full latency measurements](../results/temporal_mixers/latency.csv)

| Decoder | Standalone p95 (ms) | Blended with ridge p95 (ms) |
| --- | ---: | ---: |
| Directional ridge | 0.040 | — |
| Transformer | 0.244 | 0.251 |
| Multiscale causal convolution | 0.080 | 0.088 |
| Standard Mamba-2 | 0.250 | 0.236 |
| Compact selective SSD | 0.102 | 0.112 |
| Compact Mamba-3-style SSM | 0.126 | 0.137 |

Each configuration had a separate replay. Differences below 0.02 ms in a single run are too small to rank closely matched models. Wearable latency and power consumption require measurements on the target hardware.

## How the models use the EMG history

Sixteen simultaneous channels of forearm surface EMG capture spatial patterns and the timing of muscle activation. The task is to estimate the current signed force of all five fingers every 19.53 ms. Each estimate uses 21 RMS blocks spanning the previous 410.16 ms. We tested whether learning several timescales or maintaining a hidden state within that window improves predictions for new wearers. [HySER dataset](https://physionet.org/content/hd-semg/2.0.0/) · [Acquisition and feature extraction](wearable.md)

| Model | Use of temporal information | Trainable parameters |
| --- | --- | ---: |
| Multiscale causal convolution | Three parallel kernels read the most recent 3, 9 and 21 blocks (about 59, 176 and 410 ms). The short branch can respond to contraction onset and the long branch can summarize sustained activation. The residual block adapts InceptionTime's multiple kernel sizes to continuous force regression. | 9,469 |
| Mamba-2 | Two Hugging Face Mamba-2 residual blocks use the reference initialization, causal depthwise convolution, selective state-space layer, gating and normalization. Causal matrix multiplication evaluates the same state-space duality (SSD) computation over the 21-block window. The EMG projection has width 64, expansion factor 2, four heads of width 32, state dimension 16 and convolution width 4. Training starts from scratch. | 57,309 |
| Compact selective SSD | One layer has four heads with four real-valued state coordinates each. The input determines the write, readout and step size. Each head learns a decay rate. Computing only the window endpoint tests the core Mamba-2 recurrence in a small model. | 16,365 |
| Compact Mamba-3-style SSM | The four real coordinates per head form two rotating pairs. The model learns trapezoidal integration weights for adjacent timesteps. It uses the paper's rotation and exponential trapezoidal recurrence and omits its MIMO extension and accelerated kernels. | 17,145 |
| Existing causal Transformer | Two layers, four attention heads and width 64. The last token can attend directly to all earlier EMG blocks in the window. This is the neural reference model. | 69,829 |

InceptionTime was developed for time-series classification. The original Mamba-2 and Mamba-3 papers primarily report sequence tasks such as language modeling. All finger-force errors here come from this repository's HySER experiments. The Temporal Fusion Transformer (TFT) was designed for multi-horizon forecasts with static variables, known future inputs and historical observations. Here each prediction uses past EMG to estimate one current force vector, which motivated the choice of causal convolution, state-space models and the existing causal Transformer. [InceptionTime](https://arxiv.org/abs/1909.04939) · [Mamba-2 paper](https://proceedings.mlr.press/v235/dao24a.html) · [Mamba-2 implementation](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/models/mamba2/modeling_mamba2.py) · [Mamba-3 paper and recurrence](https://arxiv.org/html/2603.15569v1) · [TFT paper](https://research.google/pubs/temporal-fusion-transformers-for-interpretable-multi-horizon-time-series-forecasting/)

A physiology-based alternative estimates population motor-neuron discharge from high-density EMG energy and frequency maps, then regresses force from that activity. A prior study used discharge activity as intermediate supervision and reported better results than using EMG amplitude alone. Reproducing that approach would require discharge labels and a different input representation. The comparison here uses models that can learn directly from the available force labels. [Continuous finger-force decoding study](https://pubmed.ncbi.nlm.nih.gov/35247763/)

## Evaluation protocol

- Twenty participants contributed recordings on two days. In each fold, five day-one trials from 12 participants trained the models. Day-one recordings from another four participants selected the calibration penalty. Both days from the remaining four participants were reserved for personal calibration and scoring. Across five rotating folds, each participant was evaluated once as a new wearer.
- The causal filtering, 16 electrodes, history length, outputs and labels were fixed. All neural networks used the training-fold mean and standard deviation, signed voltage targets, 15 epochs of AdamW, batches of 128 and the same rotating stride-five sampling schedule. Training used seeds 17 and 29. The seed-17 Transformer reused existing weights. The two-layer standard Mamba-2 control was added after the first-seed results for the compact models were available.
- The first 0, 5 or 25 s of trial 1 on each day supplied calibration data. Five-finger measurements at 5 Hz yielded 0, 22 or 122 usable EMG–force pairs after warm-up. The neural encoder stayed fixed while ridge regression adjusted the output weights and bias. Only the validation participants determined the update penalty for each model, seed, fold and calibration budget. The ridge reference used the project's existing flexion and extension parameters. Each equal-weight blend averaged the ridge and neural predictions in voltage space.
- Trials 2–5 each contributed the same 1,060 scoring timestamps, for 160 distinct test trials. We calculated RMSE per trial and finger and weighted participants equally. Each seed produced its own predictions and errors. The table averages the two errors. A separate day-two evaluation reused the complete day-one 25 s personal profile.
- Paired intervals used 20,000 bootstrap samples of participants with replacement, keeping each person's trials, fingers and seeds together. The intervals describe variation among participants given the five fitted folds. Earlier architecture experiments used the same cohort. Generalization to other datasets requires independent validation. [Evaluation script](../scripts/evaluate_temporal_mixers.py) · [Original calibration protocol](hybrid_calibration.md)

## Reproduction

Run the commands from the repository root. The bundled fold weights support scoring directly. To retrain from raw recordings, run both training stages first. A separate CPU replay times raw EMG packet processing, filtering, RMS computation, neural encoding and calibrated output. Each prediction recomputes the current fixed window. Measuring acquisition hardware and wireless transmission latency requires separate timing.

```sh
bash scripts/download_hyser.sh --wearable
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for seed in 17 29; do
  uv run --python 3.12 scripts/evaluate_temporal_mixers.py train --seed "$seed"
  uv run --python 3.12 scripts/evaluate_temporal_mixers.py train-mamba2 --seed "$seed"
  uv run --python 3.12 scripts/evaluate_temporal_mixers.py score --seed "$seed"
done
uv run --python 3.12 scripts/evaluate_temporal_mixers.py time --seed 17
uv run --python 3.12 scripts/report_temporal_mixers.py
```
