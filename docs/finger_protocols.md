# Choosing a finger-force model and a wearer calibration

**For free five-finger movement, keep the replay's one 16-electrode decoder with separate finger heads. Calibrate once per wearer and session, sampling all five force channels at 5 Hz during 25 s of varied finger combinations.** Ask the wearer to vary the combinations and include both flexion and extension. A single-finger instrument serving only isolated contractions benefits from a different routine. Record 25 s of that finger tracking the flexion/extension cue, and update its two output heads.

### Model choice on free movement

| Model after 25 s of free calibration | Trainable coefficients in population readout or network | Day 1 RMSE | Day 2 RMSE |
| --- | ---: | ---: | ---: |
| Directional ridge, original fit with two heads per finger | 490 | **10.89** | **11.23** |
| One neural encoder, five outputs | 1,733 | 11.95 | 12.76 |
| Five independent encoders, same hidden width per finger | 8,005 | 11.97 | 12.88 |
| Five independent encoders, matched total size | 1,755 | 12.49 | 13.15 |

The same-width specialists used 4.6× as many parameters as the shared network. Their paired change in RMSE was +0.02 MVC points on day one (95% interval −0.20 to +0.29) and +0.12 on day two (−0.11 to +0.36). The original directional fit also beat the shared neural network by 1.06 points (0.66 to 1.48) and 1.53 points (1.06 to 1.98). The web replay uses the same population heads, then limits each direction’s personal update according to the movements in trial 1. Its free-movement scores are 10.93 and 11.23% MVC on these two days. [Three-seed architecture comparison](../results/finger_protocols/model_paired.csv) · [Neural trial scores](../results/finger_protocols/model_scores.csv) · [Revised replay fit](directional_calibration.md#replay-fit-across-20-wearers)

### Which calibration transfers

The next table uses the same directional ridge decoder in every row. Each cell gives day one / day two RMSE in %MVC. “Uncued” measures prediction error against the actual forces in the other four fingers during an isolated contraction.

| Calibration | Free movement, all five | Isolated movement, cued finger | Isolated movement, uncued fingers |
| --- | ---: | ---: | ---: |
| Population model, 0 s | 12.48 / 14.54 | 12.52 / 12.84 | 4.86 / 4.67 |
| Free combinations, five sensors, 25 s | **10.89 / 11.23** | 11.44 / 9.74 | 5.74 / 4.46 |
| Five fingers flex/extend synchronously, 25 s | 13.03 / 14.19 | 9.39 / 9.59 | 6.32 / 5.89 |
| Each finger in turn, five sensors, 5 × 5 s | 11.37 / 13.38 | 9.72 / 10.34 | 3.53 / 3.19 |
| Each finger in turn, one sensor, 5 × 5 s | 14.57 / 17.46 | 9.77 / 10.18 | 7.08 / 6.83 |
| Mixed free and isolated, five sensors, 25 s | 12.17 / 12.71 | 10.39 / 10.55 | 4.22 / 3.70 |
| Each finger in turn, five sensors, 5 × 25 s | 10.29 / 12.00 | 7.69 / 8.26 | **2.73 / 2.65** |
| Each finger in turn, one sensor, 5 × 25 s | 15.49 / 17.69 | **5.55 / 6.04** | 7.81 / 7.59 |

- **Equal time and usable labels.** Restarting both 25 s, five-sensor routines five times leaves 110 labels per finger. On free-movement tests, cued single-finger clips increased RMSE against the restarted free-movement clips by 0.40 points on day one (−1.57 to +1.69) and 2.06 on day two (+1.35 to +2.91). All 20 wearers favored free combinations on day two.
- **Equal number of scalar measurements.** Five sensors for 25 s of free movement and one sensor per finger for five 25 s isolated recordings both supply 625 scalar readings, of which 610 can be paired with EMG. The isolated routine reduced cued-finger error for all 20 people on both days, by 5.89 points (4.43 to 8.24) and 3.70 points (2.89 to 4.54). It increased free-movement error by 4.61 points (2.39 to 6.49) and 6.45 points (5.26 to 7.72).
- **If five outputs matter during isolated movement, measure them all.** On the same five full isolated recordings, retaining all force channels reduced error on uncued fingers from 7.81 to 2.73 on day one and from 7.59 to 2.65 on day two. It also improved transfer to free movement, while increasing error on the cued finger. If only one physical sensor is available for a 25 s free-movement application, the simulated protocol that rotates the measured finger during free combinations reached 12.12 / 13.88. Sensor relocation overhead remains unmeasured.

![Paired mean changes and 95% intervals for six calibration routines, evaluated on free movement and isolated finger contractions.](../results/finger_protocols/calibration_protocols.png)

[All day, task and finger contrasts](../results/finger_protocols/protocol_paired.csv) · [Directional trial scores](../results/finger_protocols/protocol_scores.csv)

### If the first prototype needs one finger

For free force tracking, ring and middle led with the original directional fit. The criterion is the proportional reduction in mean RMSE against always predicting zero on the same finger, pooling both days with equal wearer weights. This accounts for the different typical forces. Ring led middle by 0.45 percentage points, with a descriptive paired interval from −6.19 to +7.37. The observed leader was chosen on this cohort. The difference gives little basis to prefer one over the other.

| Finger | Zero-force RMSE | After five-finger free calibration | Error reduction vs zero |
| --- | ---: | ---: | ---: |
| Thumb | 10.39 | 10.12 | 2.7% |
| Index | 16.59 | 12.27 | 26.1% |
| Middle | 16.01 | 9.54 | 40.4% |
| Ring | 14.98 | 8.86 | 40.9% |
| Little | 14.00 | 14.51 | −3.7% |

These numbers apply to the shared five-sensor calibration. The little finger's cohort average was sensitive to individual errors. Its median wearer improved by 4.8% versus zero, while wearer 12 averaged 64.05 %MVC RMSE across days. If the prototype measures and displays a single cued digit, its own 25 s isolated calibration yielded 4.87 / 4.87 %MVC for ring and 4.73 / 4.98 for middle on separate isolated repetitions. The test used recordings from the original HySER apparatus. New hardware and a different movement distribution still require measurement. [Finger priorities and paired intervals](../results/finger_protocols/finger_priority.csv)

## Experiment design

The target use is five simultaneous signed forces during free movement. A second endpoint asks how well the same profiles predict the cued finger during isolated flexion and extension. Both use the 16-electrode causal replay features. HySER provides five synchronized force channels, free combinations of fingers, and separate prescribed repetitions for each digit. [HySER v2.0.0, Jiang et al.](https://physionet.org/content/hd-semg/2.0.0/)

Each of five folds reserves four of 20 people for testing. Twelve other people provide day-one Random training recordings, and four provide day-one validation. Each test wearer supplies a fresh calibration on each of two days. Free-movement evaluation uses Random trials 2–5, giving 160 test recordings. Single-finger evaluation uses repetition 2 for each cued digit, giving 200 more. The model always predicts all five forces from EMG. The cue identifies the column to score after prediction. The score files also record errors on the four uncued fingers.

Errors are RMSE in percentage points of each finger's direction-specific maximum voluntary contraction (%MVC). MVC recordings enter only in scoring. Trial RMSEs are averaged within finger and wearer, with equal weight per wearer. Paired 95% percentile intervals resample 20 wearers 20,000 times with seed 17. Architecture comparisons first average the three training seeds within each wearer. These exploratory intervals are conditional on the fitted folds and do not adjust for multiple comparisons.

## What each calibration asks the wearer to do

| Protocol | Recorded movement | Active acquisition time | Fitted scalar labels per finger |
| --- | --- | ---: | ---: |
| Free combinations | One continuous Random trial | 25 s | 122 |
| Synchronous | Five fingers follow the same flexion/extension cue, N-DoF combination 15 | 25 s | 122 |
| Free combinations, restarted | Five consecutive 5 s clips of Random trial 1, five sensors | 25 s | 110 |
| Each finger in turn, five sensors | Five 5 s clips, or five full 25 s repetitions | 25 / 125 s | 110 / 610 |
| Each finger in turn, one sensor | Same clips, only the cued fingertip force is supplied | 25 / 125 s | 22 / 122 |
| Free combinations, one sensor at a time | Each of five 5 s clips supplies one finger's channel, with the order rotated across wearers | 25 s | 22 |
| Mixed | 10 s of free combinations plus a 3 s cued clip for each finger, five sensors | 25 s | 107 |
| Just one chosen finger | Its full 25 s prescribed trial, only its force supplied | 25 s | 122 for this finger, 0 for the others |

All cues and slots are fixed across methods before scoring. Five-second isolated clips use seconds 8–13 of repetition 1, across a direction change. Three-second clips use seconds 9–12. Free-movement calibration uses only Random trial 1. Each clip starts with an empty causal history. Three of the 5 Hz readings in each clip occur before the first complete history. Combining recordings uses synchronized EMG/force pairs from each clip. Switching and setup time are excluded. Single-sensor arms mask the other recorded channels to emulate a movable sensor. The measurements come from the original apparatus. [Fit and evaluation](../scripts/evaluate_finger_protocols.py) · [Usable labels per wearer and finger](../results/finger_protocols/budgets.csv)

## What the model comparison changes

The directional ridge model used in this study computes 48 causal features once, then fits separate flexion and extension coefficients for each finger. With identical data and penalties, fitting its five pairs of heads separately gives the same predictions. The revised replay also estimates a shared hand gain from all five fingers. In the neural comparison, one model learns a shared 32-unit tanh layer and five outputs. A second trains five independent 32-unit encoders with one output each. A third trains five 7-unit encoders to approximately match the shared model's total parameter count. Each specialist sees all the EMG channels and only its own force target.

All neural models use the same 48 inputs, per-output training-set standardization, AdamW, minibatches and 20-epoch training schedule. Seeds are 17, 29 and 43. The calibration adjusts the output layer and bias with anchored ridge, holding the encoder fixed. For each model and seed, validation wearers select an output penalty per finger from 1, 10, 100 and 1,000 on a 25 s free-movement calibration. Those penalties are then fixed for the other cues. The directional baseline uses its existing validation-selected settings. [Model experiment](../scripts/evaluate_finger_models.py) · [Fold memberships, parameter counts and selected penalties](../results/finger_protocols/model_selections.csv)

## Reproduction

Run from the repository root. The finger download selects the raw EMG and force files for the first two repetitions of all five isolated cues on both days. The downloader verifies SHA-256 against the release manifest.

```sh
bash scripts/download_hyser.sh --wearable
bash scripts/download_hyser.sh --guided
bash scripts/download_hyser.sh --fingers
uv run --python 3.12 scripts/evaluate_finger_protocols.py
uv run --python 3.12 scripts/evaluate_finger_models.py
uv run --python 3.12 scripts/report_finger_protocols.py
```
