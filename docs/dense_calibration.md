# Calibrating the 256-electrode Transformer and directional ridge

With 25 seconds of fresh fingertip measurements, the validation-selected method reduced returning wearers’ day-two error from **23.18 to 9.94% MVC RMSE**. All 20 wearers improved. With a population model and no prior recordings from the wearer, the same calibration budget gave **10.14** on day one and **10.44** on day two. These results use trial 1 for calibration and trials 2–5 for scoring. [Trial and finger scores](../results/directional_transfer/calibration_scores.csv) · [Interactive replay](https://spencerliang0114.github.io/EMG-Finger-Force-Prediction/#results/dense-calibration)

## What worked

Each cell is the mean of 400 trial–finger RMSEs in % MVC, covering four test trials and five fingers for each of 20 wearers. “Population” starts fresh on each evaluation day. “Returning” starts from a model already personalized on the wearer’s five day-one trials. The two day-two columns use identical test recordings.

| Calibration rule | Population, day 1 · 5 s / 25 s | Population, day 2 · 5 s / 25 s | Returning, day 2 · 5 s / 25 s |
| --- | ---: | ---: | ---: |
| Before calibration | 11.66 | 13.42 | 23.18 |
| One shared gain and offset per finger | 11.86 / 11.07 | 13.41 / 12.30 | 15.32 / 12.67 |
| Two branch gains and one offset per finger | 11.93 / 11.51 | 13.62 / 12.52 | 13.24 / 11.19 |
| Full update to both readouts | 11.95 / 10.34 | 12.94 / **10.38** | **12.00 / 9.60** |
| Per-finger update on the 0.25 grid | **11.43** / 10.14 | 12.83 / 10.44 | 13.03 / 9.99 |
| Continuous per-finger update with trial rotation | 11.53 / **9.95** | **12.77** / 10.44 | 13.44 / 9.82 |
| Method selected on validation wearers | 11.71 / 10.14 | 13.15 / 10.44 | 13.03 / 9.94 |

The previously successful trial-rotation method had the lowest observed 25-second mean for a first-time wearer on day one. Its reduction versus the frozen population model was 1.71 MVC points (paired 95% interval 0.18–2.82, 17/20 improved). On day two the full readout update had the lowest mean for both starting models. For returning wearers its reduction was 13.58 points (8.03–20.24, 20/20 improved). These are comparisons of individual methods on the test cohort. [Paired effects for every method](../results/directional_transfer/paired.csv)

The validation-selected row measures a decision that can be made before seeing each test wearer. At 25 seconds, the reduction was 1.52 points for first-time day one (−0.23 to 2.74, 16/20 improved), 2.98 for first-time day two (2.37–3.65, 20/20) and 13.24 for returning day two (7.87–19.71, 20/20). For first-time day one, five seconds slightly raised the selected method’s mean error, from 11.66 to 11.71. [Fold settings and selected methods](../results/directional_transfer/calibration_settings.csv) · [RMSE, MAE and R²](../results/directional_transfer/summary.csv)

### How much did yesterday’s recordings add?

On the same day-two test trials, the frozen personalized model scored 23.18 and the frozen population model scored 13.42. After 25 seconds, the validation-selected rules gave **9.94 versus 10.44**. Starting with a personal model lowered error for 14/20 wearers, with a mean advantage of 0.50 points (95% interval −0.35 to 1.29). Holding the update rule fixed to the full readout fit gave **9.60 versus 10.38**, a 0.78-point advantage (0.29–1.29, 16/20 improved). This paired comparison measures the value of day-one personalization after both models receive the same fresh readings. [Day-two starting-model comparisons](../results/directional_transfer/day_two_history.csv)

## What each model knew

- **Four labeled trials today.** The separate within-person benchmark pretrains the Transformer on all 190 trials from the other 19 people, fine-tunes it on four fully labeled trials from the target day, fits directional ridge on those four, and predicts the fifth. The equal blend scored **6.3577% MVC** on 200 held-out trials. All five same-day trials already have assigned roles. Measuring an additional, independent 25-second calibration on that exact fit would require another recording. [Training strategies](training_strategies.md)
- **First-time calibration.** Five participant folds each used 12 day-one donors, four validation wearers and four test wearers. Pretraining covered all 63,600 scored donor windows once. Donor data supplied feature scaling, the 200-component PCA, force scaling and the population readouts. Validation wearers’ day-one recordings selected the population ridge penalty and calibration settings. Each held-out wearer started from the population model on both days and calibrated independently.
- **Returning calibration.** The same donor Transformer was fine-tuned on all five of the wearer’s day-one trials. Directional ridge was fitted to those five trials with its penalty chosen by inner trial holdout. Day two started with both personalized branches frozen. The four validation wearers underwent the same day-one fit and day-two calibration to choose settings. Each test wearer’s day-two trial 1 then supplied their personal correction. The large frozen error quantifies the cost of carrying this strongly personalized model across days.

Both calibration protocols predict transducer volts using the 256 offline-preprocessed electrodes. They average the signed directional ridge and Transformer predictions equally. The ridge branch pools 21 RMS blocks into three bands per electrode. The Transformer reads 21 PCA tokens. The same-day benchmark trains in % MVC, while the calibration models learn volts so fresh MVC measurements are unnecessary for fitting a held-out wearer. The wearer’s independent session MVC references supply the evaluation scale. [Evaluator](../scripts/evaluate_dense_calibration.py) · [Benchmark architecture](pipeline.md#model-architectures)

## How the short update works

Trial 1 supplies five-finger force readings at 5 Hz. The 5- and 25-second budgets yield 25 and 125 readings. The first three precede the first complete 410 ms EMG history, leaving **22 or 122 usable pairs**. Each force reading uses the most recent completed EMG history. All methods use the same pairs and keep the encoder and preprocessing fixed.

The gain methods fit nonnegative gains with a signed offset. The full readout update fits regularized corrections to the ten directional linear heads and the Transformer's five outputs. The grid and rotated methods start from that update and retain a fraction between zero and one for each finger. Grid selection uses trial 1 of the validation wearers and steps of 0.25. Rotation lets each of their five trials supply the readings in turn, and learns a continuous fraction using the other four trials. Validation chooses one rule per fold, protocol and budget on trial-1 support and trials 2–5. Each reported test trial contributes 1,060 timestamps per finger. All neural fits use seed 17. Paired intervals resample the 20 wearers 20,000 times and describe participant variation for those fits.

## Reproduce

From the repository root, with the Random and MVC records installed:

```sh
bash scripts/download_hyser.sh --paper
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --python 3.12 scripts/evaluate_dense_calibration.py --device mps
uv run --python 3.12 scripts/report_dense_calibration.py
uv run --python 3.12 scripts/replay_calibration.py
```

The recorded neural run used Apple Metal. The evaluator also accepts `--device cpu` or `--device cuda`. In **Results → Hybrid calibration**, choose the starting model, day, budget, update rule and finger. The curves show participant 20’s trial 5. The table and paired interval use all 20 wearers. [Bundled replay predictions](../results/directional_transfer/calibration_replay.npz)
