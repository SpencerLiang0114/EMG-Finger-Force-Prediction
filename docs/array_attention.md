# Do different fingers benefit from attending to different EMG arrays?

**Different fingers depended on different arrays. Giving each finger an additional dynamic array weight increased held-out force error.** On day two, replacing the distal extensor array with its training mean raised index-finger RMSE by 5.06 %MVC points. Replacing the proximal extensor array raised middle-finger RMSE by 7.00 points. The calibrated 256-electrode decoder already captured this distinction. Its five-finger RMSE rose from 10.17 to 11.20% MVC with cross-wearer attention and to 10.67% MVC with attention learned from the wearer's own 25-second calibration. [Paired comparisons](../results/array_attention/paired.csv)

## Where the project combines the four arrays

| Decoder | How the electrodes enter the model | How the five fingers differ |
| --- | --- | --- |
| 16-electrode web replay | Four sites from each of ED, EP, FD and FP. Three successive time-band averages of channel RMS give 48 features per prediction. Each head reads all 48. | Each finger has flexion and extension coefficients with penalties that favor the corresponding muscle group. The replay updates each direction according to its movement in trial 1. Subtracting rectified flexion from rectified extension gives signed force. [Replay fit](directional_calibration.md#web-replay) |
| 256-electrode FIR, Transformer and Mamba research paths | Every 40 EMG samples, each electrode contributes RMS, waveform length, zero crossings and slope sign changes. Joint standardization and PCA map the 1,024 features to 200 components. These mix all four grids before temporal modeling. | FIR has finger-specific linear outputs. The neural models share a temporal encoder and have five output rows. Transformer self-attention runs over successive time blocks. The earlier within-person hybrid used a learned FIR share. The current winner averages the Transformer with a directional ridge branch that retains each electrode’s RMS and physical location. |

HySER identifies every electrode by array, row and column. ED and EP cover distal and proximal extensor regions, FD and FP the corresponding flexor regions. Force recordings provide the aligned training, calibration and evaluation targets. The streaming model emits a prediction every 19.53 ms from 410.16 ms of EMG history. [HySER recording layout](https://physionet.org/content/hd-semg/2.0.0/readme.txt) · [Streaming features and decoder](../scripts/wearable_decoder.py) · [Dense features and PCA](../scripts/reproduce_random.py) · [Neural encoders](../scripts/sequence_models.py) · [Winning within-person blend](within_subject_mixers.md)

## Research basis

Hu et al. mapped forearm activity during individual finger extensions. Index and middle finger activation centers separated along the length of the forearm, with index more distal and middle more proximal. Ring and little finger activation patterns overlapped substantially. This motivates a finger-specific weighting rule while allowing multiple digits to draw on the same region. [Hu et al., Frontiers in Physiology, 2015](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2015.00279/full)

Baracat et al. studied the same HySER Random task. They used motor-unit activation maps to select 32 of 256 channels for finger-force regression. Their protocol yielded 6.32% MVC RMSE with 32 channels and 5.57% MVC with 256. That experiment tested electrode selection. The experiment below asks how much a second layer of spatial weighting adds once the decoder already has a coefficient for each electrode, time band, finger and direction. [Baracat et al., IEEE EMBC, 2024](https://pubmed.ncbi.nlm.nih.gov/40039881/)

## Matched attention experiment

All cells give held-out RMSE in %MVC. Each participant has equal weight. Both layouts use the raw causal directional decoder and the same calibration budget. The 256-channel column tests its dense counterpart, a separate architecture from the offline PCA models above.

| Array weighting | 16 ch, day 1 | 16 ch, day 2 | 256 ch, day 1 | 256 ch, day 2 |
| --- | ---: | ---: | ---: | ---: |
| Calibrated directional decoder, original fit | **10.89** | **11.23** | **10.30** | **10.17** |
| Fixed weights per finger, learned on other wearers | 11.51 | 12.14 | 11.01 | 10.79 |
| Dynamic weights shared by the hand, learned on other wearers | 11.07 | 11.64 | 10.46 | 10.45 |
| Dynamic weights per finger, learned on other wearers | 11.26 | 12.20 | 10.95 | 11.20 |
| Same per-finger attention on mixed electrode groups | 11.66 | 12.43 | 10.67 | 10.71 |
| Dynamic weights shared by the hand, learned on the wearer | 11.29 | 11.61 | 10.62 | 10.36 |
| Dynamic weights per finger, learned on the wearer | 11.88 | 11.67 | 11.12 | 10.67 |

Cross-wearer per-finger attention increased day-two RMSE by **0.96 points** for 16 channels (paired 95% interval +0.58 to +1.44) and **1.03 points** for 256 (+0.63 to +1.52). Two of 20 participants improved at each density. The individual calibration follow-up also increased day-two RMSE, by 0.44 points (+0.12 to +0.77) and 0.50 points (+0.22 to +0.81), respectively. The dense baseline and cross-wearer gate scored 55.02 and 60.65 mV, so the increase was also present in transducer units. [Trial and finger scores](../results/array_attention/scores.csv)

On day one, the 16-channel cross-wearer gate reduced the mean little-finger error by 1.11 points, with a paired interval of −3.84 to +0.44. On day two the same finger's error rose by 1.47 points. Mixing electrodes from different arrays gave lower day-two dense RMSE than the physical grouping by 0.49 points (+0.11 to +0.97 for physical minus mixed). This control uses one fixed, balanced regrouping.

![Participant-bootstrap changes in RMSE for each finger and hand, and errors after masking individual arrays](../results/array_attention/array_attention.png)

## Which region does each prediction use?

The table gives the change in day-two RMSE when the **frozen 256-channel baseline** receives the training mean in place of one array. All feature bands for the array are replaced together. Each cell compares the same finger and trial with and without that array's observed signal.

| Finger | Distal extensor (ED) | Proximal extensor (EP) | Distal flexor (FD) | Proximal flexor (FP) |
| --- | ---: | ---: | ---: | ---: |
| Thumb | +1.15 | +0.27 | +1.61 | +0.71 |
| Index | **+5.06** | +1.94 | +3.39 | +1.36 |
| Middle | +0.72 | **+7.00** | +3.83 | +2.73 |
| Ring | +2.43 | +3.41 | +2.05 | +3.49 |
| Little | +1.88 | +1.24 | +2.82 | +1.08 |

For index and middle fingers the largest changes align with the proximal–distal pattern in the extension study. HySER Random includes flexion, extension and simultaneous movements. These occlusions measure reliance of a fitted predictor under an artificial input change. Neighboring muscles, co-contraction and correlated electrodes limit anatomical localization. The base coefficients and gate also act together. For example, the dense day-two middle-finger gate gave its highest average share to FD (28.7%), while masking EP had the largest cost for the baseline. [Average cross-wearer attention shares by recording](../results/array_attention/shares.csv)

## How the comparison was run

1. Rotate five participant folds. Twelve people supply all five day-one training trials for the directional head. Four other people select the population and calibration penalties by validation voltage RMSE. The same four supply the day-one data for fitting cross-wearer gates. Both days of the remaining four people are held out for scoring. All folds use the same existing split definitions. [Fold membership and selections](../results/array_attention/selections.csv)
2. For each wearer and day, calibrate on trial 1 using five simultaneous force readings at 5 Hz for 25 seconds. Of the 125 measurement times, 122 have a complete EMG history. Score trials 2–5 at the same 1,060 timestamps per trial, with independent direction- and finger-specific MVC values used only for reporting test error. This gives 160 distinct scored trials. The 16-channel baseline reproduced the published RMSEs for all 800 trial–finger pairs to within 0.000001 %MVC. [Existing calibration study](directional_calibration.md)
3. Decompose each calibrated linear head into its intercept and four signed array contributions. At each prediction, the dynamic gate reads the recent standardized RMS averaged over the electrodes of each array, passed through tanh. A linear projection and a four-way softmax give the shares for each finger. Multiply the shares by four, weight the four contributions for both directional heads, then rectify and subtract. Equal shares reproduce the original signed prediction. The static gate has only a learned intercept. The hand-shared gate uses one set of logits for all five fingers. [Attention implementation](../scripts/array_attention.py)
4. Fit each cross-wearer gate on every fourth scored window of the four validation wearers' day-one trials 2–5, with their heads calibrated on their own trial 1. Minimize mean squared voltage error standardized by the population training force SD for each finger. Use a fixed squared-coefficient penalty of 0.02 per gate, averaged across fingers. The mixed-array control uses the same model and fitting procedure with an equal number of electrodes from each physical array in every artificial group, using seed 17.
5. The **exploratory personal-gate follow-up** uses only the 122 paired trial-1 readings from the scored wearer. Hold out each of three chronological blocks, fit directional coefficients on the other readings, and exclude neighboring readings whose 410 ms EMG histories would overlap. Fit the gate to the resulting out-of-fit predictions and raw voltages. Use all 122 pairs for the final directional head. Coefficients and gate remain fixed throughout trials 2–5. [Evaluation code](../scripts/evaluate_array_attention.py)
6. Compute RMSE within each trial and finger, average trials within each participant, then resample the 20 paired participant differences 20,000 times with seed 17. Intervals are pointwise and conditional on the fitted folds. Both days come from the same participants. The results cover array-level reweighting on a calibrated readout. Finer spatial encoders trained jointly with a temporal model would need a separate comparison. [Score summaries and figure](../scripts/report_array_attention.py)

## Reproduce

A second full run from the raw recordings reproduced all 17,600 score rows, fold selections, gates, attention summaries, paired intervals and the figure byte for byte. Run from the repository root with the raw Random and MVC recordings for both days.

```sh
bash scripts/download_hyser.sh --wearable
uv run --python 3.12 scripts/evaluate_array_attention.py
uv run --python 3.12 scripts/report_array_attention.py
```
