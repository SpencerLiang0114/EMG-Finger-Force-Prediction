# EMGForce research review

Pretraining the Transformer on the other 19 wearers, fine-tuning on four same-day trials, and averaging its output with personal directional ridge gave **6.3577% MVC RMSE**. [Model and validation](within_subject_mixers.md) The new-wearer experiments ask how much a few finger-force measurements can teach a decoder about a person wearing it for the first time. The next experiment I would run changes what the wearer does during calibration. The next benchmark control I would run gives ridge the same opportunity as the Transformer to learn a force offset.

## What the current results support

| Question | Result | Interpretation |
| --- | --- | --- |
| Can you decode another trial from the same person and visit? | The pretrained directional blend scored 6.3577% MVC, down from 6.6184 with personal-only training. All 20 wearer means fell (paired reduction 0.1930–0.3307 points, 95% interval). | Complete-trial holdouts used offline-filtered inputs and one training seed. [Training controls](training_strategies.md) |
| How much can 25 seconds of calibration change the dense hybrid? | On day two, the validation-selected update lowered RMSE from 13.42 to 10.44% MVC from a population start and from 23.18 to 9.94 from a personalized day-one start. All 20 wearers improved in both comparisons. | Trial 1 supplies 122 usable pairs. The same four later trials per person score both starting models. [Dense calibration](dense_calibration.md) |
| Can you personalize a 16-electrode streaming decoder? | With 25 s of fresh calibration, the directional head reduced day-two RMSE from 11.97 to 11.23% MVC versus the signed sparse head. The paired reduction was 0.74 MVC points, 95% interval 0.53–0.95. | This comparison holds the electrodes, wearer, label budget and scoring trials fixed. It supports a benefit from the directional architecture. |
| Does the replay fit improve on the population model? | The 25-second fit lowered five-finger mean RMSE on 143 of 160 grouped trials and MAE on 141. On the selected day-one replay, mean RMSE was 16.27 before calibration, 9.58 with the original fit and 9.27 with the revised fit. | The replay limits weight updates for directions with few trial-1 readings. Individual fingers, timestamps and trials can still have larger errors. [Paired replay evaluation](directional_calibration.md#web-replay) |
| What is most valuable about the calibration recording? | In the signed decoder, spreading the same 125 readings over 25 s instead of concentrating them in 5 s reduced day-two RMSE by 3.02 points. Both schedules yielded 122 distinct pairs. | The time span matters even at equal label count. Which contractions account for the benefit is still open. |

I verified the original benchmark by recomputing the headline means from the saved trial–finger scores. All 54 tests in that review passed. [Benchmark and fold definitions](reproduction.md) · [Directional controls](directional_calibration.md) · [Matched sampling schedules](../results/sparse_calibration/schedule.csv)

## A five-second experiment on the existing recordings

At 5 Hz, five seconds provides 22 usable readings. The directional fit used as the control estimated a regularized correction to 49 coefficients per head. I tested a smaller update on the same recordings. Freeze the population weights and fit just two nonnegative gains per finger, one for the predicted extension magnitude and one for flexion. Penalize departure from gain one. Each finger then has 22 measurements for two personal parameters.

| Fresh trial-1 calibration | Day 1 RMSE (%MVC) | Day 2 RMSE (%MVC) |
| --- | ---: | ---: |
| Directional population, 0 s | 12.48 | 14.54 |
| Original directional update with prior floor, 5 s | 12.81 | **13.94** |
| Two personal gains per finger, 5 s | **12.19** | 14.11 |

Against the population model, the gains reduced error by 0.28 points on day one (paired 95% interval 0.13–0.45, 17/20 improved) and 0.43 on day two (0.12–0.82, 14/20 improved). Against the fit with the prior floor, the mean changes for the two-gain method were −0.61 points on day one (−1.67 to +0.17, 9/20 improved) and +0.17 on day two (−0.46 to +0.77, 10/20 improved). The day-one improvement was unevenly distributed. I would keep both methods as controls in the next experiment.

This was an exploratory reanalysis after inspecting the cohort. I reused the five existing participant folds and their selected directional population models. A separate five-second day-one validation step selected the gain penalty before scoring trials 2–5 on either day. All 800 grouped population trial–finger RMSE values matched the stored values exactly. Intervals resample people and are conditional on the fitted folds. [Original five-second comparisons](../results/directional_calibration/paired.csv) · [Population model and evaluation code](../scripts/evaluate_directional_calibration.py)

## Experiments in priority order

### 1. Change the calibration movements before buying more labels

The first five seconds of a random trial can omit an entire force direction. In the 40 participant–day support recordings, I examined the raw five-finger measurements accepted by the 5 Hz schedule after warm-up. At five seconds, 13 of 200 participant–day–finger combinations contained readings on only one side of zero, affecting 10 of the 40 recordings. At 25 seconds, the count fell to 2 of 200. Crossing zero can also reflect sensor noise, so sign counts alone overstate useful coverage. [Sampling and alignment](../scripts/evaluate_sparse_calibration.py)

Start with an offline comparison of random versus prescribed calibration using HySER's single-finger and prescribed multi-finger recordings. Choose the schedule on development people. Match force readings, usable pairs, and elapsed acquisition time, including warm-up and transitions. Keep truth for Random trials 2–5 sealed from the fit. For separate recorded bouts, reset the filter at each boundary and describe the result as a replay of prescribed movements. A continuous 25-second prompted routine needs a fresh recording to measure real transition time. Barsotti et al. trained on individual-finger tasks and tested online control of combined targets. Their combined-target hit rate differed substantially from the single-finger rate, a reason to score mixed contractions explicitly. [HySER tasks and recordings](https://physionet.org/content/hd-semg/2.0.0/) · [Barsotti et al., IEEE Robotics and Automation Letters, 2019](https://doi.org/10.1109/LRA.2018.2885753)

Use the original full update, the two-gain fit and the population model on identical support data. Start with a fixed movement schedule. The replay now weights each direction’s update by the strength and frequency of that direction in trial 1. A further comparison could keep a direction’s population gain when force variation falls below the sensor noise floor, with the threshold chosen on validation wearers. Report paired participant mean RMSE, number of people improved and worst participant regression on both days. [Replay evaluation](directional_calibration.md#replay-fit-across-20-wearers)

### 2. Give the offline ridge baseline a trainable intercept

Both paper FIR and tuned ridge omit an intercept. The Transformer restores the training target mean and has a learned output bias. Across the four training trials in each outer fold, the median absolute mean force over the 1,000 fold–finger combinations is 2.54% MVC, and the 90th percentile is 7.82%. That difference in model design could explain some of the 0.7754-point gap. Those target means do not measure how much. [Linear model specification](reproduction.md#ridge-fir-control) · [Neural head and target restoration](../scripts/sequence_models.py)

Keep the published reproduction. Add a comparator that centers the design and targets on the inner training trials, fits ridge, and restores the target mean when predicting. Refit those statistics in each outer fold. Keep the same alpha grid, timestamps and participant-paired analysis. Then test a small nonlinear temporal convolution on the same 21 PCA tokens and repeat the neural comparison across predeclared seeds. These controls distinguish gains associated with an offset, nonlinear temporal modeling and the particular attention architecture.

### 3. Test transfer to a wearable after the electrodes move

The current montage picks four fixed sites from each grid. The signed wearable's day-one profile carried onto day two scored 14.75% MVC, compared with 11.87% after fresh 25-second continuous calibration. Jiang et al. found that random channel masks during training improved cross-day finger-force regression with 256 electrodes. Roy et al. explicitly tested removing and reapplying arrays and simulated channel loss across three sessions in eight participants, using index and middle finger forces. Both give a concrete precedent for testing your sparse montage. [Current carry-over comparison](wearable.md) · [Jiang et al., IEEE TNSRE, 2022](https://doi.org/10.1109/TNSRE.2022.3194246) · [Roy et al., Journal of Neural Engineering, 2026](https://pubmed.ncbi.nlm.nih.gov/41775058/)

Use the existing dense raw recordings to move the 16 sampled sites by one grid position or remove a channel for an entire recording. Compare clean training with masked training while holding the 16 sites, personal update and force budget fixed. Evaluate clean day two, shifted day two and channel loss separately, each with zero, carried and fresh calibration. The previous Mamba experiment combined predictions from shifted **dense** maps at calibration time. This experiment changes the sparse input seen by a streaming decoder. [Previous spatial calibration](five_second_calibration.md#electrode-shifts-and-test-order)

Zanghieri et al. also released a particularly relevant benchmark and code. On HySER Random they trained separately on each person's day one and evaluated on that person's day two, used sparse regression to select channels, and deployed their event encoder on a GAP9 microcontroller. Their reported **8.42% MVC is MAE**. To compare systems, reproduce their train/test allocation, metric and channel budget explicitly. A budget-matched next step for your project would compare the fixed 16 sites with a common 16-site layout selected on training participants. [Zanghieri et al., IEEE Sensors Journal, 2024](https://doi.org/10.1109/JSEN.2024.3359917) · [Authors' runnable project](https://github.com/pulp-bio/hdsemg-force-regression)

### 4. Give one nonlinear model the wearable's actual inputs

Your wearable summarizes 21 RMS blocks into three averages per channel. This discards timing differences inside each average. First fit a ridge head to all 21 ordered RMS blocks from the same 16 electrodes. Then compare a small causal temporal convolution on the identical blocks and history. Train its shared weights on population participants and freeze them during personal calibration. This comparison measures the value of retaining temporal detail separately from learning a nonlinear mapping. If the coarse envelope is the limiting factor, try trailing spectral features under the same 410 ms history budget. Zhang et al.'s open force interface uses a compact CNN over forearm EMG spectrograms and includes the synchronized data and model code. Their pressure-contact task differs from HySER's signed flexion/extension task. [Streaming feature construction](../scripts/wearable_decoder.py) · [Zhang et al., ACM Transactions on Graphics, 2022](https://doi.org/10.1145/3550454.3555461) · [Code and data](https://github.com/NYU-ICL/xr-emg-force-interface)

Require comparisons on the same raw causal inputs, participants, scoring times and 0/5/25-second budgets. Alongside RMSE, measure false force at rest, peak attenuation, and delay at contraction onset. Report start-up time, update cadence and compute time separately. The existing 410 ms history, 19.53 ms update interval and 0.035 ms desktop p95 compute time describe different properties. A synchronized force trace and actual target hardware are needed to measure response latency in use. [Current streaming timings](../results/directional_calibration/latency.csv)

## Evaluation changes with the highest return

- **Audit the failures in two units.** On participant 12, day one, 25-second directional calibration raised mean error across fingers from 11.30 to 25.74% MVC. Little-finger RMSE went from 23.28 to 87.48% MVC and from 41.4 to 65.2 mV. Its extension MVC reference was 51.14 mV. Personalization worsened the voltage prediction as well, and the small denominator magnified the reported percentage. Retain this wearer in the primary result. Show per-direction error and calibration force range next to the MVC reference. [Grouped trial scores](../results/directional_calibration/scores.csv) · [MVC diagnostic](wearable.md#where-calibration-fails)
- **Match selection to the use case.** The original directional study selected settings on 25-second validation voltage RMSE and also reported five-second %MVC performance. Select for each declared budget or specify a fixed weighting across budgets. If %MVC is the primary endpoint, use independent MVC references from validation participants to select it, keeping test-wearer MVC out of adaptation. Report voltage metrics alongside it. [Directional study selection code](../scripts/evaluate_directional_calibration.py)
- **Reserve fresh evidence.** Some day-one participants informed method development, and the five-second revision followed inspection of this cohort. Freeze one candidate, comparator, label budget and evaluation before collecting new wearers or a new donning session. With existing data, rotate which trial supplies calibration as a sensitivity analysis. Average within wearer before computing intervals, since these rotations reuse recordings. [Development and evaluation history](directional_calibration.md#evaluation)

<details>
<summary>Reproduce the exploratory two-gain experiment</summary>

From the repository root, after the wearable data download, run the following command. It reads the existing recordings and score files and prints the paired results. For each finger the two design columns are negative rectified flexion and positive rectified extension. Both the design and signed force are divided by that finger's training-population voltage SD. The objective is mean squared standardized error plus the selected penalty times the squared distance of the two gains from one.

```sh
PYTHONPATH=scripts uv run --python 3.12 --with numpy==2.3.5 --with scipy==1.15.3 --with wfdb==6.2.0 python - <<'PY'
import csv
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from cross_user_fir import SCORED, trial_metrics
from evaluate_directional_calibration import population_heads
from evaluate_sparse_calibration import paired_comparison, sparse_pairs
from evaluate_wearable import DATA, grouped_folds, load_session, select_decoder
from reproduce_random import force_targets, mvc_scales
from wearable_decoder import ELECTRODES, FINGERS

root = Path("results/directional_calibration")
with (root / "selections.csv").open() as stream:
    alphas = {int(r["fold"]): float(r["population_alpha"]) for r in csv.DictReader(stream)
              if (r["protocol"], r["method"], r["selected"]) == ("grouped", "anatomical", "True")}
reference = defaultdict(dict)
with (root / "scores.csv").open() as stream:
    for r in csv.DictReader(stream):
        if r["protocol"] == "grouped" and (r["method"], r["calibration_s"]) in (
                ("directional_population", "0"), ("prior_floor", "5")):
            key = int(r["subject"]), int(r["test_trial"]), r["finger"]
            reference[int(r["session"]), r["method"]][key] = float(r["rmse_pct_mvc"])

@cache
def session(person, day):
    return load_session(DATA, person, day, ELECTRODES)

def branches(base, features):
    output = ((features - base.mean) / base.scale) @ base.weights + base.bias
    flex, ext = np.hsplit(np.maximum(output, 0), 2)
    return np.stack((-flex, ext), axis=2)

def gains(base, support, strength, scale):
    x, y = sparse_pairs(support, 5, 5)
    assert len(x) == 22
    design = branches(base, x) / scale[None, :, None]
    target = y / scale
    prior = np.sqrt(len(x) * strength)
    return np.stack([nnls(np.vstack((design[:, f], prior * np.eye(2))),
                          np.r_[target[:, f], prior, prior])[0] for f in range(5)])

def predict(base, trial, weights):
    return (branches(base, trial.scored_x) * weights).sum(axis=2)

def validation_rmse(base, validation, strength, scale):
    errors = []
    for trials in validation:
        weights = gains(base, trials[0], strength, scale)
        for trial in trials[1:]:
            errors.append(np.sqrt(np.mean((predict(base, trial, weights) - trial.scored_v)**2, axis=0)))
    return np.mean(errors)

frozen = []
for fold, (train, valid, test) in enumerate(grouped_folds(), 1):
    training = [session(s, 1) for s in train]
    validation = [session(s, 1) for s in valid]
    start, _ = select_decoder(training, validation, ELECTRODES)
    base = next(model for name, alpha, model, _ in population_heads(start, training)
                if name == "anatomical" and alpha == alphas[fold])
    scale = np.concatenate([t.scored_v for trials in training for t in trials]).std(axis=0)
    strength = min((0.001, 0.01, 0.1, 1.0), key=lambda a: validation_rmse(base, validation, a, scale))
    frozen.append((test, base, strength, scale))

scores = defaultdict(dict)
for test, base, strength, scale in frozen:
    for person in test:
        for day in (1, 2):
            trials = session(person, day)
            weights = gains(base, trials[0], strength, scale)
            mvc = mvc_scales(DATA / "mvc_dataset" / f"subject{person:02d}_session{day}")
            for i, trial in enumerate(trials[1:], 2):
                target = force_targets(trial.force, mvc)[SCORED]
                original = trial_metrics(base.predict(trial.scored_x), trial.scored_v, target, mvc)
                candidate = trial_metrics(predict(base, trial, weights), trial.scored_v, target, mvc)
                for f, finger in enumerate(FINGERS):
                    key = person, i, finger
                    assert abs(original["rmse_pct_mvc"][f] - reference[day, "directional_population"][key]) < 1e-8
                    scores[day][key] = candidate["rmse_pct_mvc"][f]
draws = np.random.default_rng(17).integers(20, size=(20_000, 20))
for day in (1, 2):
    for name in ("directional_population", "prior_floor"):
        print(day, name, paired_comparison(reference[day, name], scores[day], draws))
PY
```

</details>
