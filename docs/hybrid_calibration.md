# Calibrating the finger-force hybrid

**For the 16-electrode hybrid, the lowest day-two RMSE in the α comparison came from learning a continuous weight for each finger while rotating the calibration trial on day-one validation wearers.** Against the original 0.25 grid, RMSE fell from 13.42 to 13.16% MVC with five seconds of fresh calibration and from 11.09 to 10.94 with 25 seconds. Day-one means rose from 11.53 to 11.82 and from 10.03 to 10.13. Both days used the weights learned before evaluating each held-out wearer. [Paired α comparisons](../results/calibration_hybrid/update_paired.csv)

The 256-electrode pretrained Transformer + directional ridge has its own sparse-calibration study. With 25 seconds on returning wearers, the validation-selected update lowered day-two RMSE from 23.18 to 9.94% MVC across 20 wearers. [Dense hybrid calibration and replay](dense_calibration.md)

In a separate 256-electrode study, a 25-second recalibration lowered day-two RMSE from 19.41 to 15.63% MVC on six returning wearers. A common gain and offset per finger reached 15.91. Both studies sampled raw fingertip voltages at 5 Hz during calibration. [Returning-wearer scores](../results/calibration_hybrid/transfer_scores.csv)

![Compared with the 0.25 grid, continuous α with trial rotation raises day-one mean RMSE and lowers day-two RMSE at both budgets. The right panel shows the separate six-wearer transfer study.](../results/calibration_hybrid/calibration_results.png)

## Returning wearers with the earlier FIR–Transformer hybrid

For each participant, fit the original FIR and causal Transformer on all five day-one trials. Freeze both branches and the previously published gate trained on participants 01–14. On day two, the wearer supplies either 25 readings over five seconds or 125 readings over 25 seconds from trial 1. Trials 2–5 supply the scores. Participants 01–14 select each ridge penalty. Participants 15–20 provide the final 24 test trials. This measures overnight transfer with the original offline-preprocessed 256-electrode signals. [Original hybrid](finger_hybrid.md) · [Transfer experiment](../scripts/evaluate_hybrid_day_transfer.py)

| Day-two RMSE (%MVC) | 0 s | 5 s | 25 s |
| --- | ---: | ---: | ---: |
| Frozen day-one hybrid | 19.41 | — | — |
| Offset per finger | — | 16.75 | 16.65 |
| One gain and offset per finger | — | 16.44 | 15.91 |
| Separate FIR and Transformer gains plus one offset per finger | — | **16.39** | **15.63** |

The last method scales the two contributions *after* the original gate weights them. Each gain is nonnegative and regularized toward one. Offsets are regularized toward zero. Fits use the wearer’s day-one force scales to interpret sparse day-two voltages. Day-two MVC references enter only when scoring predictions. [Selected penalties](../results/calibration_hybrid/transfer_selections.csv)

At 25 seconds, all five finger means improved over the frozen model. Thumb, index, middle, ring and little finger went from 16.67, 23.79, 21.12, 15.71 and 19.78 to **15.71, 17.64, 15.50, 14.65 and 14.66% MVC**. The overall reduction was 3.78 MVC points (paired 95% interval 0.42–8.70). Four of six people improved. Wearer 15 contributed a 15.50-point reduction. Averaging the other five gives a 1.44-point reduction. The extra benefit of separate branch gains over a common gain was 0.28 points (95% interval −0.01 to 0.70). [Paired effects by finger](../results/calibration_hybrid/transfer_paired.csv)

## First-time wearers with 16 electrodes

The directional ridge head and a causal Transformer used the same 21 consecutive RMS blocks from 16 raw electrodes. The directional head pools the blocks into three time bands per electrode. The Transformer reads the 21 ordered blocks and learns a signed five-finger voltage output. All hybrid scores below use the original directional fit. The neural branch freezes its encoder and fits a ridge correction to its output weights and biases. Three readings fall before the first complete history, leaving 22 or 122 paired observations. The standalone replay uses the same population ridge heads with updates weighted by trial-1 movement in each direction. [Encoder and calibration API](../scripts/calibration_hybrid.py) · [Standalone replay results](directional_calibration.md#replay-fit-across-20-wearers)

| Mean RMSE (%MVC) | Day 1, 0 s | Day 1, 5 s | Day 1, 25 s | Day 2, 0 s | Day 2, 5 s | Day 2, 25 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Directional ridge, original fit | 12.48 | 12.81 | 10.89 | 14.54 | 13.94 | 11.23 |
| Two gains per finger on directional population heads | 12.48 | 12.19 | 11.74 | 14.54 | 14.11 | 13.21 |
| Transformer with calibrated output head | 13.20 | 14.53 | 11.31 | 16.08 | 15.81 | 12.04 |
| Equal blend of calibrated branches | 11.79 | 12.53 | 10.49 | 13.96 | 13.55 | 10.96 |
| One learned branch weight for the hand | 11.75 | 12.51 | 10.46 | 13.83 | 13.38 | 10.92 |
| One learned branch weight per finger | 11.84 | 12.48 | 10.45 | 13.95 | 13.68 | 10.99 |
| Force-dependent branch weights per finger | 11.79 | 12.28 | 10.46 | 14.09 | 13.48 | 10.94 |
| Wearer-specific branch weights per finger | 11.84 | 13.01 | 10.69 | 13.95 | 13.84 | 10.93 |
| Gate family selected on validation wearers | 11.79 | 12.59 | 10.49 | 14.03 | 13.78 | 10.96 |

At 25 seconds the validation-selected gate lowered RMSE versus directional ridge for **18/20 wearers on day one** (mean reduction 0.40 points, 95% interval 0.11–0.67) and **12/20 on day two** (0.27 points, interval −0.004 to 0.63). The 50/50 blend was within 0.01 points of the selected gate on both days. The more elaborate gate selection supplied little additional benefit at that budget. [All paired comparisons](../results/calibration_hybrid/paired.csv)

### Original 0.25-grid experiment

The first experiment showed that applying both full five-second updates could make the ensemble worse than its zero-label starting point. This prompted an **exploratory follow-up on the same 20 people**. Start with the equal blend of the two population predictions. For each finger, add a fraction of the difference between the personally calibrated equal blend and that starting point. Day-one validation wearers select the fraction from 0, 0.25, 0.5, 0.75 and 1 for each budget. The shared-fraction and fixed-half controls use exactly the same branches and readings.

| Fraction of personal update retained | Day 1, 5 s | Day 1, 25 s | Day 2, 5 s | Day 2, 25 s |
| --- | ---: | ---: | ---: | ---: |
| Full update | 12.53 | 10.49 | 13.55 | **10.96** |
| Fixed half update | 11.75 | 10.35 | **13.31** | 11.58 |
| Learned shared fraction | 12.07 | 10.48 | 13.45 | 11.34 |
| Learned fraction per finger | **11.53** | **10.03** | 13.42 | 11.09 |

Relative to directional ridge at five seconds, the per-finger update lowered day-one RMSE by **1.28 points** (95% interval 0.50–2.20, 16/20 wearers improved) and day-two RMSE by **0.52 points** (−0.38 to 1.33, 12/20 improved). Against its *own* uncalibrated blend, five seconds of measurements reduced error by 0.26 points on day one (0.005–0.56) and 0.54 points on day two (0.13–0.99). At 25 seconds the per-finger update beat directional ridge by 0.85 points on day one (0.10–1.97) and 0.15 on day two (−0.19 to 0.54). Day-two full calibration retained an advantage over shrinking the equal blend at 25 seconds. [Per-finger estimates and intervals](../results/calibration_hybrid/paired.csv)

At five seconds the per-finger update improved every day-one finger mean. On day two, thumb, index and middle improved, while ring went from 12.26 to 12.85 and little went from 14.49 to 14.81% MVC. Wearer 18 had the largest day-two hand-average regression against directional ridge at five seconds, up 5.39 points. This matters when choosing a short procedure for a particular wearer.

### Learning a continuous α per finger

The five original candidates fixed the resolution of the search. Each fold still learned its own α for each finger and calibration budget. The follow-up fit the same prediction, `B₀ + α · (B₁ − B₀)`, with the same saved branches, head penalties, and force readings. Each weight multiplies one finger’s personal correction in volts. A grid with step 0.01 supplies the fine-grid control. The continuous fit refines the best grid point within its two neighboring points, retaining the grid value or an endpoint if it gives lower validation error. The loss averages trial RMSE in %MVC equally over the day-one validation wearers. [Fitting code](../scripts/evaluate_update_weights.py) · [Weights by fold, budget and finger](../results/calibration_hybrid/update_weights.csv)

| Mean RMSE (%MVC) | Day 1, 5 s | Day 1, 25 s | Day 2, 5 s | Day 2, 25 s |
| --- | ---: | ---: | ---: | ---: |
| Full personal correction (α = 1) | 12.525 | 10.493 | 13.547 | 10.963 |
| Original 0.25 grid | 11.531 | **10.032** | 13.424 | 11.086 |
| 0.01 grid | 11.526 | 10.147 | 13.368 | 11.094 |
| Continuous α | **11.526** | 10.150 | 13.367 | 11.095 |
| Continuous α adapted to the wearer's calibration trial | 11.982 | 10.371 | 13.378 | 11.045 |
| Continuous α learned with validation trial rotation | 11.824 | 10.134 | **13.163** | **10.942** |

The wearer-adaptive method splits trial 1 into three blocks, predicts each with readouts fit outside its 410 ms overlap guard, and fits a bounded per-finger least-squares weight on those predictions. One mixing coefficient per fold and budget controls how much of this estimate to use. It is fitted on the four validation wearers, each time estimating the continuous prior from the other three. An unobserved correction keeps its prior. [Calibration implementation](../scripts/calibration_hybrid.py)

After the first comparison, we tested whether learning from more calibration movements would help. For each of the four day-one validation wearers, use each trial in turn to fit the personal readouts and score that fit on the other four. The 20 calibration examples per fold train five continuous α values per budget. The four held-out wearers in that fold still give just one calibration recording each day. Both their days are excluded from fitting α. [Held-out trial, finger and α values](../results/calibration_hybrid/update_scores.csv)

On day two, rotation reduced RMSE against the original grid by **0.262 MVC points at 5 s** (paired 95% interval 0.097–0.462, 16/20 wearers improved) and **0.144 at 25 s** (0.050–0.235, 18/20 improved). On day one the means rose by 0.293 and 0.102. Wearer 12 had the largest day-one increases at both budgets, 6.47 and 3.30 points. Averaging both days and budgets equally gave 11.516 versus 11.518 for the original grid, a change of −0.003 (−0.152 to +0.240). The clearest benefit is on day two. These exploratory comparisons reuse the original cohort. The intervals resample whole wearers and are unadjusted for multiple comparisons. [Paired effects and participant counts](../results/calibration_hybrid/update_paired.csv)

## Research and evaluation design

Gijsberts et al. demonstrated that small updates to a nonlinear regressor could help maintain EMG finger-force predictions across sessions. Their study used ten participants and incremental ridge on random Fourier features. Baldacchino et al. tested a Bayesian mixture of experts for finger-force regression on 40 NinaPro participants. These results motivated comparing restricted personal updates and mixtures against each individual model on identical support recordings. [Gijsberts et al., 2014](https://doi.org/10.3389/fnbot.2014.00008) · [Baldacchino et al., 2018](https://doi.org/10.3389/fbioe.2018.00013)

Each wearable fold trains the encoder on 12 day-one participants, uses four different day-one participants for validation and scores four held-out people on both days. The encoder uses seed 17 and 15 fixed epochs. RMS and target scaling are fitted only on the training participants. The released directional settings and all 2,400 corresponding trial–finger RMSEs reproduce the existing benchmark. Each held-out person calibrates afresh on trial 1 of that day. The 160 distinct scoring trials supply 1,060 timestamps apiece. All predictions are in volts before conversion to evaluation %MVC. [Fold membership and selections](../results/calibration_hybrid/selections.csv) · [Existing directional controls](directional_calibration.md)

For the initial gate-family comparison, rotate one of the four validation people out, select the neural penalty on the other three and fit the gate there. Rank the gate families by the four omitted wearers’ mean %MVC RMSE, then refit on all four. The published directional branch settings stay fixed throughout this comparison. The amplitude gate sees the two predictions in units of training force SD, with knots at 0, 1 and 3 SDs. The wearer-specific gate estimates a separate branch preference from three contiguous blocks of personal calibration readings. While predicting each block, remove training readings with overlapping 410 ms EMG histories. Shrink each estimated preference toward the validation-derived fraction. This follows the out-of-fit prediction principle used in stacking. [Breiman, *Stacked Regressions*](https://statistics.berkeley.edu/tech-reports/367) · [Gate fitting and controls](../scripts/evaluate_calibration_hybrid.py)

All intervals use 20,000 paired participant-bootstrap draws with fixed fitted predictions. The 16-electrode and 256-electrode studies differ in prior wearer data, preprocessing and test cohort. Their improvements are measured against controls within each study.

## Reproduce and use the fitted models

From the repository root, these commands evaluate the five saved wearable encoders, refit the returning-wearer models and regenerate the figure. The two downloads supply the relevant recordings.

```sh
bash scripts/download_hyser.sh --wearable
bash scripts/download_hyser.sh --paper
uv run --python 3.12 scripts/evaluate_calibration_hybrid.py
uv run --python 3.12 scripts/evaluate_update_weights.py
uv run --python 3.12 scripts/evaluate_hybrid_day_transfer.py
uv run --python 3.12 scripts/report_hybrid_calibration.py
```

To retrain the five population Transformers, run `uv run --python 3.12 scripts/calibration_hybrid.py` before the wearable evaluation. The reported encoder training used PyTorch MPS, and the wearable scoring used CPU. The returning-wearer fits used MPS.

This example uses the fold that held out wearer 18, their first five seconds of measurements and a separate test trial. Run it with the evaluator’s dependencies and `PYTHONPATH=scripts`.

```python
from calibration_hybrid import OUTPUT, calibrate_hybrid, sparse_histories
from evaluate_wearable import DATA, load_session
from wearable_decoder import ELECTRODES

trials = load_session(DATA, 18, 1, ELECTRODES, ordered=True)
histories, volts, ends = sparse_histories(trials[0], 5)
profile = calibrate_hybrid(OUTPUT, 5, 5, histories, volts, ends, gate="update_rotated")
predictions_v = profile.predict(trials[1].scored_x)
```

For the original 0.25 grid, use `gate="update_finger"`. The other α comparisons are `update_grid01`, `update_continuous` and `update_adaptive`. Use `gate="equal"` for the 50/50 branch blend or `gate="selected"` for the rule chosen inside the original validation comparison. A single 21-block history produces one five-finger prediction. [Saved encoders, directional models, gates and results](../results/calibration_hybrid/) · [Raw-record replay tests](../tests/test_hybrid_calibration.py)
