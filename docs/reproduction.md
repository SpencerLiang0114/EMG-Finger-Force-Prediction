# Reproducing the HySER Random-task FIR benchmark

Jiang et al. report a mean finger-force prediction error of **8.57% MVC** for the Random task in Table VII. Each fold predicts a new 25 s trial from the same participant and recording session. The reference implementation is the authors' MATLAB toolbox at commit `ec26459026bef12246dfb1658d05298ee5442457`. [Paper, Table VII](https://doi.org/10.1109/TNSRE.2021.3082551) · [Authors' Random-task script](https://github.com/Open-EXG/Toolbox-Hyser/blob/ec26459026bef12246dfb1658d05298ee5442457/main_random.m)

## Results

The Python run obtained **8.5745 ± 5.2679% MVC** across the full cohort. All **100 subject–finger mean RMSEs** match their published entries when rounded to two decimals. The largest absolute difference from a printed cell was 0.00492 percentage points of MVC. The 200 held-out trials each contributed 1,060 timestamps with five simultaneous predictions. [Per-trial and per-finger results](../results/random_fir_folds.csv)

| Finger | Table VII RMSE, %MVC (mean ± SD) | Reproduced RMSE, %MVC (mean ± SD) | Reproduced MAE, %MVC | Mean trial R² |
| --- | ---: | ---: | ---: | ---: |
| Thumb | 8.03 ± 2.72 | 8.0261 ± 2.7238 | 6.1681 | −0.628 |
| Index | 8.63 ± 2.48 | 8.6296 ± 2.4783 | 6.8749 | 0.394 |
| Middle | 7.59 ± 2.58 | 7.5922 ± 2.5844 | 6.0393 | 0.531 |
| Ring | 7.23 ± 3.01 | 7.2335 ± 3.0056 | 5.6066 | 0.583 |
| Little | 11.39 ± 10.19 | 11.3910 ± 10.1854 | 9.0404 | −0.088 |
| **All fingers** | **8.57 ± 5.27** | **8.5745 ± 5.2679** | **6.7458** | **0.158** |

The largest subject–finger mean was 50.6427% MVC for subject 12's little finger (paper 50.64). MAE and R² are additional measurements. R² uses each held-out trial and finger's own force variance. For example, subject 04's thumb in session 1, trial 4 had a target standard deviation of 0.56% MVC and RMSE of 2.85% MVC, giving R² = −25.04. Across all 1,000 trial–finger scores, median R² was 0.569.

The run used Python 3.12.13 on an Apple M5 Pro CPU with NumPy 2.3.5, SciPy 1.15.3 and WFDB 6.2.0. The runner pins its Python dependencies. [Runnable implementation](../scripts/reproduce_random.py)

## Within-subject neural comparison

The causal Transformer scored **7.4065% MVC RMSE**, a **13.62% reduction** from the reproduced FIR baseline. Every participant had a lower mean RMSE, and the cohort mean fell for each finger. Mamba scored **9.0993% MVC**, 6.12% higher than FIR. [Neural fold scores](../results/within_subject_models.csv) · [Paired FIR scores](../results/random_fir_folds.csv)

| Model | RMSE (%MVC, mean ± SD) | Difference from FIR (points) | MAE (%MVC) | Mean trial R² | Participants with lower RMSE than FIR |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIR | 8.5745 ± 5.2679 | — | 6.7458 | 0.158 | — |
| Ridge FIR without intercept | 8.1819 ± 4.8093 | −0.3926 | 6.4059 | 0.287 | 19/20 |
| Ridge FIR with intercept | **7.2486 ± 4.6163** | **−1.3258** | **5.6003** | **0.398** | 20/20 |
| Mamba | 9.0993 ± 4.6356 | +0.5248 | 6.8150 | 0.225 | 3/20 |
| Transformer | 7.4065 ± 4.7236 | −1.1680 | 5.6547 | 0.387 | 20/20 |

The mean and sample SD follow Table VII. First average each participant and finger’s ten trial RMSEs across both sessions, then summarize the 100 participant–finger means.

| Mean RMSE (%MVC) | Thumb | Index | Middle | Ring | Little |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIR | 8.03 | 8.63 | 7.59 | 7.23 | 11.39 |
| Ridge FIR without intercept | 7.42 | 8.35 | 7.36 | 7.09 | 10.68 |
| Ridge FIR with intercept | 6.85 | **7.26** | **5.97** | **6.07** | **10.10** |
| Mamba | 7.60 | 9.45 | 8.79 | 8.42 | 11.25 |
| Transformer | **6.45** | 7.29 | 6.45 | 6.53 | 10.31 |

![Paired difference in mean RMSE for Mamba and Transformer versus FIR for each of the 20 participants](../results/within_subject_paired_rmse.png)

Each point compares the same participant’s ten trials and five fingers. Values below zero favor the neural model. The paired 95% bootstrap interval for the mean difference from FIR was −1.43 to −0.94 points for the Transformer and +0.27 to +0.79 for Mamba. These intervals resample the 20 participants with replacement (20,000 draws, seed 17).

Mamba and the causal Transformer use the FIR runner’s trial loader, MVC targets and leave-one-trial-out folds. Each of the 200 folds fits feature scaling and PCA on all four training trials. Each input spans 21 consecutive EMG windows from one trial. All three models score the same 1,060 timestamps and five fingers in each held-out trial. [Authors’ split](https://github.com/Open-EXG/Toolbox-Hyser/blob/ec26459026bef12246dfb1658d05298ee5442457/main_random.m) · [Neural evaluation runner](../scripts/within_subject_models.py)

Both networks start from scratch in every fold with seed 17. Each fit uses the final checkpoint after 15 fixed epochs. Training standardizes each finger’s %MVC targets using the four training trials, and inference restores the original %MVC units. Each epoch visits every fifth training target with a rotating offset. This gives 105 AdamW updates per fit and visits all 4,240 training targets three times. The architectures and optimizer settings match the cross-user experiment. All 400 neural fits ran on an Apple M5 Pro using PyTorch’s Metal backend. [Model configurations](cross_user_models.md#protocol) · [Training code](../scripts/sequence_models.py)

For participant 01, session 1, all 5,300 held-out histories matched the FIR design exactly after reordering the columns. An independent rerun reproduced all 50 neural trial–finger results for that session.

Run both architectures on the full paper cohort from the repository root. The runner also prints the FIR error on the matching folds when given a subset of participants or sessions.

```sh
uv run --python 3.12 scripts/within_subject_models.py --output results/within_subject_models.csv
```

### Ridge FIR control

**An unpenalized intercept reversed the comparison with the Transformer.** Ridge without an intercept scored 8.1819% MVC and the Transformer led it by 0.7754 points. Ridge with an intercept scored 7.2486%, improving on the original ridge for all 20 people (mean reduction 0.9333 points, paired 95% interval 0.663–1.232). The intercept model beat the Transformer for 13 of 20 people and by 0.1578 points on average (0.016–0.309). [Original ridge folds](../results/within_subject_ridge.csv) · [Intercept ridge folds](../results/within_subject_ridge_intercept.csv) · [Paired estimates](../results/within_subject_ridge_intercept_paired.csv)

Both ridge variants use the same 200 test folds, 4,200 predictors and five %MVC targets as the published FIR. For each held-out trial, the four remaining trials select the ridge penalty by inner leave-one-trial-out validation. Fit standardization, PCA and ridge on three trials, score the fourth, and rotate all four ways. Choose the penalty with the lowest mean trial–finger RMSE from 0.1, 1, 10, 100 and 1,000. Refit scaling, PCA and ridge on all four outer training trials and score the fifth. For the intercept variant, center the final design matrix and the targets on the current training split. Subtract the training design mean at prediction time and restore the training target mean. Only the slopes receive a penalty.

Without an intercept, the inner validation chose a penalty of 1 for 29 folds, 10 for 157 and 100 for 14. With an intercept the counts were 112, 85 and 3. Independent primal solves for participant 01, session 1, trial 5 selected 10 and 1 respectively and reproduced all 15 held-out metrics for each variant within 8 × 10⁻¹³.

```sh
uv run --python 3.12 scripts/within_subject_ridge.py
uv run --python 3.12 scripts/within_subject_ridge.py --intercept
```

## Data

The experiment uses 200 Random trials (20 subjects × 2 sessions × 5 trials) and 400 independent MVC force records (one per subject, session, finger and direction). The 1,600 signal files and three release metadata files total 5,256,145,027 bytes. Including local checksum manifests, the dataset occupies **5.26 GB**. [Download and rerun instructions](../README.md#reproduce-the-paper) · [HySER v2.0.0](https://physionet.org/content/hd-semg/2.0.0/)

The v1.0.0 and v2.0.0 manifests agree on all 1,599 benchmark signal files they share. Version 2 includes the remaining force signal for subject 10, session 1, trial 1. All selected v2 files passed SHA-256 verification. [Original manifest](https://physionet.org/files/hd-semg/1.0.0/SHA256SUMS.txt) · [v2 manifest](https://physionet.org/files/hd-semg/2.0.0/SHA256SUMS.txt)

## Protocol

1. **Decode the signals.** Apply the WFDB header gains and baselines. Each trial contains 256 preprocessed EMG channels at 2,048 Hz and five force channels at 100 Hz. The force channels are thumb, index, middle, ring and little finger.
2. **Build the targets.** For each finger and direction, average the largest 200 absolute readings in its MVC recording. Divide each force measurement by that finger's flexion MVC for negative values or extension MVC for positive values. Apply an eighth-order zero-phase 10 Hz Butterworth low-pass filter, resample to 2,048 Hz and average each successive 40 samples. Report the targets and errors in percentage points of MVC. [MVC reference](https://github.com/Open-EXG/Toolbox-Hyser/blob/ec26459026bef12246dfb1658d05298ee5442457/function/get_mvc.m) · [Force preprocessing](https://github.com/Open-EXG/Toolbox-Hyser/blob/ec26459026bef12246dfb1658d05298ee5442457/function/preprocess_force.m)
3. **Extract and scale features.** In each 40-sample EMG window, compute channelwise RMS, waveform length (sum of absolute differences × 2,048/40), zero crossings and slope sign changes. Both count features use a 0.0004 V difference threshold. Using all windows from the four training trials, fit the mean, sample standard deviation and top 200 PCA directions. Apply those training statistics to the held-out trial. [Feature extraction](https://github.com/Open-EXG/Toolbox-Hyser/blob/ec26459026bef12246dfb1658d05298ee5442457/main_random.m) · [Fold-specific normalization](https://github.com/Open-EXG/Toolbox-Hyser/blob/ec26459026bef12246dfb1658d05298ee5442457/function/feature_normalize.m)
4. **Fit and score the FIR.** The toolbox trims 100 feature windows at each end (1.953 s at the actual 51.2 Hz update rate). Each remaining prediction uses the current window and 20 past windows of the same trial. This leaves 1,060 scored timestamps per trial, or 4,240 training rows and 4,200 input columns per fold. Solve least squares with a singular-value cutoff of 0.05 times the largest singular value and no intercept. The Python runner solves all five right-hand sides together. [FIR training](https://github.com/Open-EXG/Toolbox-Hyser/blob/ec26459026bef12246dfb1658d05298ee5442457/function/e_sifir_trn.m) · [Python runner](../scripts/reproduce_random.py)
5. **Aggregate like Table VII.** Compute each finger's RMSE over the 1,060 held-out predictions. Average the ten trial RMSEs per subject and finger across the two sessions. Each finger's reported mean and sample SD are across 20 subjects. The grand mean and sample SD are across the 100 subject–finger means.

## Smaller exploratory download

From the repository root, run the following command with Bash, `curl`, and `shasum` installed.

```sh
bash scripts/download_hyser.sh
```

The default download selects about 1.3 GB of Random-task data in `data/hyser/2.0.0/`, which Git ignores. It covers subjects **01–10**, **session 1**, and **trials 1–5**. Each trial has a preprocessed EMG record and a measured force record, each with a WFDB header (`.hea`) and signal file (`.dat`). Use `--paper` for MVC-normalized experiments. [PhysioNet Random dataset](https://physionet.org/content/hd-semg/2.0.0/random_dataset/)

The downloader checks every file against the release's SHA-256 manifest. Rerunning it skips valid files and replaces missing or damaged ones. To verify the local copy offline, run this from the repository root.

```sh
(cd data/hyser/2.0.0 && shasum -a 256 --check --status SHA256SUMS.selected)
```

## Read a paired sample

This example uses `uv` to read subject 01's first 250 ms of EMG and the five force measurements at 250 ms. WFDB applies the gains and offsets in each record's header.

```sh
uv run --isolated --python 3.12 --with wfdb==6.2.0 python - <<'PY'
from pathlib import Path
import wfdb

subject = Path("data/hyser/2.0.0/random_dataset/subject01_session1")
emg = wfdb.read_record(subject / "random_preprocess_sample1", layout="uniform", stop=512)
force = wfdb.read_record(subject / "random_force_sample1", layout="uniform", start=25, stop=26)
print(emg.signals.values.shape)  # (512, 256)
for channel, value in zip(force.metadata.signals, force.signals.values[0]):
    print(channel.name, value, channel.units)
PY
```
