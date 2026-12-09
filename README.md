# EMGForce · Finger force prediction from surface EMG

EMGForce estimates five simultaneous finger forces from forearm EMG. The within-subject linear FIR benchmark reached **8.5745% MVC RMSE** on 200 held-out trials, matching Jiang et al.'s published **8.57% MVC**. On three unseen participants, FIR error fell from **18.65% MVC** to **11.00% MVC** with five seconds of labeled calibration. [Table VII reproduction](docs/reproduction.md) · [Cross-user results](docs/cross_user_fir.md) · [Research plan](docs/pipeline.md)

## Reproduce the paper

Run from the repository root with Bash, `curl`, `shasum` and `uv`. The full HySER v2.0.0 release is 142.8 GB uncompressed. The paper download selects **5.26 GB** and reuses files already present. It includes the preprocessed Random EMG, measured force and maximum voluntary contraction (MVC) force references for all 20 participants and both sessions. [PhysioNet release](https://physionet.org/content/hd-semg/2.0.0/)

```sh
bash scripts/download_hyser.sh --paper
uv run --python 3.12 scripts/reproduce_random.py --output results/random_fir_folds.csv
```

The runner fits four trials and scores the fifth, for 200 held-out trials. To rerun just participant 01, add `--subjects 1` and choose a separate output path. To verify every input offline, run `(cd data/hyser/2.0.0 && shasum -a 256 --check --status SHA256SUMS.paper)`. The saved CSV contains RMSE, MAE and R² for each trial and finger. [Fold metrics](results/random_fir_folds.csv)

On those same 200 within-subject folds, the causal Transformer scored **7.4065% MVC RMSE** and Mamba scored **9.0993% MVC**. The Transformer reduced mean error by 13.62% from FIR and improved on FIR for all 20 participants. Run the paired comparison below. [Within-subject results](docs/reproduction.md#within-subject-neural-comparison) · [Neural fold metrics](results/within_subject_models.csv)

```sh
uv run --python 3.12 scripts/within_subject_models.py --output results/within_subject_models.csv
```

Ridge FIR, tuned using only the four training trials in each fold, scored **8.1819% MVC**. The Transformer beat tuned ridge for all 20 participants. [Ridge protocol and results](docs/reproduction.md#ridge-fir-control)

## Run the cross-user FIR

With the paper dataset downloaded, run the session-1 experiment from the repository root.

```sh
uv run --python 3.12 scripts/cross_user_fir.py
```

Participants 01–14 train the FIR, 15–17 select the calibration penalty, and 18–20 provide the final test. Each held-out participant supplies up to 25 labeled seconds from trial 1. All calibration budgets are evaluated on trials 2–5. [Protocol and results](docs/cross_user_fir.md) · [Per-trial and per-finger metrics](results/cross_user_fir.csv)

## Compare Mamba, Transformer and the FIR baselines

In the 21-window comparison with affine calibration, the Transformer had the lowest zero-shot RMSE (12.81% MVC), FIR led at five labeled seconds (11.00% MVC), and Mamba led at 25 seconds (10.09% MVC). The command runs all four models, with three training seeds per neural model.

```sh
uv run --python 3.12 scripts/compare_models.py
```

Use `--models mamba` for Mamba alone or add `--cpu-latency` to time batch-one predictions. [Model comparison](docs/cross_user_models.md) · [Per-trial scores](results/cross_user_models.csv)

## Compare history length and head calibration

With 25 labeled seconds, refitting Mamba's final layer reduced test RMSE to **8.84% MVC** on the three held-out participants. The five-second FIR achieved **11.00% MVC**. Validation selected a 21-window Mamba and a 50-window Transformer. [Results and reproduction commands](docs/context_calibration.md) · [Saved checkpoints](results/context_models/) · [Held-out replay traces](docs/context_calibration.md#cpu-inference-and-replay)

## Five-second calibration with the original Mamba head

A local EMG correction around half the original Mamba output reached **10.16% MVC RMSE** on test participants 18–20, compared with **11.00%** for five-second FIR. On their second-session recordings it scored **15.21%** against **16.49%** for FIR. The fixed 0.5× gain alone scored 10.21% and 15.37%, respectively. A separate electrode-shift calibration won on validation and trailed FIR on the first test. [Protocol, controls and participant results](docs/five_second_calibration.md) · [Trial and finger scores](results/local_calibration.csv)

## Get the smaller exploratory subset

From the repository root, run the following command with Bash, `curl`, and `shasum` installed.

```sh
bash scripts/download_hyser.sh
```

The default download selects about 1.3 GB of Random-task data in `data/hyser/2.0.0/`, which Git ignores. It covers subjects **01–10**, **session 1**, and **trials 1–5**. Each trial has a preprocessed EMG record and a measured force record, each with a WFDB header (`.hea`) and signal file (`.dat`). Use `--paper` above for MVC-normalized experiments. [PhysioNet Random dataset](https://physionet.org/content/hd-semg/2.0.0/random_dataset/)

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

## Attribution

Xinyu Jiang, Chenyun Dai, Xiangyu Liu, and Jiahao Fan released HySER v2.0.0 on PhysioNet in 2023 under the Open Data Commons Attribution License v1.0. The download includes the license, the authors' readme, and the equipment specifications. [Dataset DOI](https://doi.org/10.13026/hxan-pe94) · [Original research paper](https://doi.org/10.1109/TNSRE.2021.3082551) · [PhysioNet platform citation](https://doi.org/10.1038/s44360-026-00096-z)
