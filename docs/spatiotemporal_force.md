# Does modeling electrode layout and EMG timing separately improve finger-force prediction across days?

Adding an electrode-array spatial block to a selective state-space model lowered error for 17 of 20 new wearers on day one and 10 of 20 on day two. After a fresh 25-second day-two calibration, the condition closest to deployment, the spatial models with diagonal and selective temporal blocks scored **11.25 and 11.39% MVC RMSE**, respectively, when blended equally with directional ridge. The existing Transformer and ridge blend scored **10.99% MVC** under the same conditions. [Trial summaries](../results/spatiotemporal_force/summary.csv) · [Paired participant comparisons](../results/spatiotemporal_force/paired.csv)

## Adapting FacePhys to forearm EMG

FacePhys estimates pulse from facial video. It uses two-dimensional convolution for spatial structure in each frame and a state-space model for changes over time. Its temporal normalization addresses lighting variation and drift, and its complex-valued state transitions help represent the cardiac cycle. Finger force includes sustained flexion, extension and aperiodic changes. This experiment retains the project's causal filtering and amplitude-sensitive RMS features to test separate spatial and temporal modeling on the same input. [FacePhys, sections 3.3–3.5](https://arxiv.org/html/2512.06275)

- **Spatial block.** The block operates independently at each timestep. On each of the four forearm arrays (ED, EP, FD and FP), we take the intersections of rows 3 and 6 with columns 3 and 6. Eight shared 2×2 filters each see all four values within an array. A GELU activation and a projection back to the four sites produce a residual that is added to the input. Within the block, each array is processed independently. The prediction head can combine all four arrays. The block adds 76 parameters. [Electrode layout and signals](https://physionet.org/content/hd-semg/2.0.0/readme.txt) · [Implementation](../scripts/spatiotemporal_force.py)
- **Diagonal state-space block.** Each electrode has three learned decay rates and three learned output gains. Each state accumulates past activation according to `h[t] = a·h[t−1] + (1−a)·x[t]`, with initial half-lives of 1, 4 and 12 blocks. States start at zero in each 21-block window. Their endpoint values are added to three fixed time-band means. Four ablations share the same 32-dimensional prediction-head design to isolate the effects of the temporal block, the spatial block and their combination.
- **Selective state-space block (SSD).** This variant uses the project's existing 64-dimensional, four-head temporal encoder. The EMG at each timestep determines the write and step size. The final timestep determines the readout. We compared versions of the same encoder with and without the preceding spatial block. The paired models used identical initial values for their common weights and the same training batch order. [SSD formulation](https://proceedings.mlr.press/v235/dao24a.html) · [Project temporal models](temporal_mixers.md)
- **Parameter-matched layout control.** A fixed permutation assigns one site from each array to each group and covers all four row–column positions within each group. The original electrode order is restored after the spatial block. The permutation changes only which electrodes can interact inside the block.

## Results on held-out participants

The table reports mean five-finger RMSE in % MVC. Lower values indicate better predictions. Each neural fit is scored separately before averaging the errors across two training seeds. The last three rows average the indicated neural predictions and the same directional ridge predictions in voltage space.

| Model | Neural parameters | Day 1, 0 s | Day 1, 25 s | Day 2, 0 s | Day 2, 25 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three time-band means + prediction head | 1,797 | 13.99 | 11.84 | 15.94 | 12.55 |
| Add spatial block | 1,873 | 14.29 | 12.16 | 16.25 | 12.80 |
| Add diagonal temporal block | 1,893 | 14.00 | 11.95 | 15.93 | 12.54 |
| Spatial + diagonal temporal blocks | 1,969 | 14.20 | 12.06 | 16.36 | 12.72 |
| Same blocks, mixed array groups | 1,969 | 14.13 | 12.13 | 16.08 | 12.83 |
| Selective SSD | 16,365 | 14.10 | 12.31 | 16.62 | 13.11 |
| Spatial block + selective SSD | 16,441 | 14.07 | 11.92 | 16.57 | 13.08 |
| Directional ridge | — | 12.48 | 10.89 | 14.54 | 11.23 |
| Causal Transformer | 69,829 | 13.05 | 11.33 | 15.95 | 12.02 |
| Transformer + ridge | 69,829 | **11.74** | **10.52** | **13.95** | **10.99** |
| Spatial + diagonal temporal blocks + ridge | 1,969 | 12.27 | 10.83 | 14.23 | 11.25 |
| Spatial block + selective SSD + ridge | 16,441 | 12.22 | 10.73 | 14.26 | 11.39 |

**The effect of the spatial block depended on the temporal encoder and the test day.** Adding the block to the selective SSD changed day-one RMSE by −0.39 MVC percentage points (paired 95% participant interval −0.63 to −0.17). On day two the change was −0.03 points (−0.22 to +0.17). In the compact diagonal model, physical array groups scored 0.11 points lower than parameter-matched mixed groups on day two (−0.32 to +0.10). These 16-electrode results offer limited evidence of a cross-day benefit from preserving the physical grouping.

**The existing Transformer had lower error under the same blending rule.** On day two, the diagonal model blend scored 0.26 points higher than the Transformer blend (+0.10 to +0.44), and the selective model blend scored 0.41 points higher (+0.26 to +0.55). For the lowest cross-day error in this comparison, the existing Transformer blend is the preferred model. The compact networks have fewer parameters. Latency and energy use on a wearable still need to be measured.

![Paired participant differences in RMSE and 95% intervals for six model comparisons after 25 s of same-day recalibration. Negative values favor the first model.](../results/spatiotemporal_force/paired.png)

## Evaluation protocol

The experiment used 16 raw EMG channels from 20 HySER Random participants on two days. In each of five rotating folds, five day-one trials from 12 people trained the models. Another four people's day-one data selected the output-head ridge penalty for 25 s calibration. The remaining four people were scored independently on both days. The training fold supplied the EMG and force normalization parameters. Each new model trained for 15 epochs of AdamW with seeds 17 and 29, using the project's existing sampling schedule, loss and training budget. [Evaluation script](../scripts/evaluate_spatiotemporal_force.py) · [Training and data splits](../scripts/evaluate_wearable.py)

Predictions use the latest 21 RMS blocks of 40 samples each, spanning 410.16 ms at 2,048 Hz. For 25 s calibration, only the synchronized 5 Hz force readings from trial 1 on the test day update the output layer. Of 125 readings, 122 have a complete EMG history. Each of trials 2–5 contributes 1,060 windows for evaluation, giving 160 distinct test recordings. We calculated RMSE per trial and finger, then weighted each participant equally. Paired intervals use 20,000 bootstrap resamples of the 20 participants and keep each person's two seeds, fingers and trials together. The intervals describe variation for this cohort and these fitted folds, without adjustment for multiple comparisons. Other architecture experiments in this project used the same participants. [HySER dataset](https://physionet.org/content/hd-semg/2.0.0/) · [Aggregation and completeness checks](../scripts/report_spatiotemporal_force.py)

## Other architectures from the literature

| Approach | Relevance to finger-force prediction |
| --- | --- |
| Compact causal temporal convolutional network (TCN) | A study on HySER used a small TCN for multi-finger force regression and updated it online to adapt across days. A follow-up could vary which layer is updated during personal calibration. This project has already tested multiscale convolution with a fixed encoder. The paper reports cross-day MAE, while this table reports RMSE. [sEMG-Driven Hand Dynamics Estimation](https://pubmed.ncbi.nlm.nih.gov/38885102/) · [Multiscale convolution experiment](temporal_mixers.md) |
| Spatiotemporal convolution on dense electrode grids | In a 50-person, 64-channel biceps study, a three-dimensional TCN jointly extracted spatial and temporal features. Another study used spatial maps of motor-unit activity to select 32 electrodes on the same HySER Random data used here. Local convolution on complete 8×8 arrays, with the same participant splits, could test how much spatial information is lost when sampling 16 channels. [Three-dimensional TCN for force estimation](https://doi.org/10.1109/MeMeA60663.2024.10596729) · [HySER electrode selection](https://pubmed.ncbi.nlm.nih.gov/40039881/) |
| Motor-unit discharge encoder + TFR-Net (2026) | This approach decomposes dense EMG into motor-unit discharges, then learns how discharge activity accumulates over time and how each finger weights each motor unit. The paper tested multi-finger extension in 10 people. After validating discharge decomposition on HySER, this approach could distinguish limitations of the RMS representation from those of the temporal model. [TFR-Net](https://pubmed.ncbi.nlm.nih.gov/41734115/) · [Cross-day motor-unit finger-force study](https://bpb-us-e1.wpmucdn.com/sites.psu.edu/dist/6/152850/files/2025/09/Ruan25_TIM_LongForcePredict.pdf) |

## Reproduction

Run from the repository root. The evaluation command retrains and scores seven variants across five folds and two seeds. With the fold weights in place, add `--score-only` to rescore them. The report reads the two-seed temporal experiment results for its reference models.

```sh
bash scripts/download_hyser.sh --wearable
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
uv run --python 3.12 scripts/evaluate_spatiotemporal_force.py
uv run --python 3.12 scripts/report_spatiotemporal_force.py
```
